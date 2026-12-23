"""Step 3 of Section 4: Score predictions generated on Colab/Kaggle locally against zudio.db.
Uses the exact same metrics (strict, relaxed, with_order, novel vs seen template, bootstrap CI) as evaluate.py.
Usage:
    python score_predictions.py qwen3b_base_preds.csv --split validation
    python score_predictions.py qwen3b_lora_preds.csv --split validation
    python score_predictions.py qwen3b_lora_preds.csv --split test
"""
import argparse, collections, sqlite3
import pandas as pd
import safety, llm
from evalutil import norm, nlist, relaxed_ok, has_order, skeleton, wilson, cluster_ci


def gold_raw(sql, db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    r = con.execute(sql).fetchall()
    con.close()
    return r


def short(rows, n=3):
    return "None" if rows is None else f"{len(rows)} rows: " + repr(rows[:n])[:300]


def frac(s):
    k, n = int(s.sum()), len(s)
    return f"{k}/{n} ({100 * k / n:.1f}%)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_csv", help="CSV file downloaded from Colab with columns: eval_split, question, gold_sql, pred_sql")
    ap.add_argument("--split", default="validation", help="validation | test | challenge | user_challenge")
    ap.add_argument("--db", default="zudio.db")
    ap.add_argument("--train-csv", default="zudio_multilingual_text_to_sql_dataset.csv")
    ap.add_argument("--out", default="", help="Output scored CSV compatible with compare_runs.py")
    a = ap.parse_args()

    df = pd.read_csv(a.pred_csv)
    if "eval_split" in df.columns:
        df = df[df["eval_split"] == a.split].copy()

    tr = pd.read_csv(a.train_csv)
    train_sk = {skeleton(q) for q in tr[tr.split == "train"]["query"].unique()}
    has_intent = "intent_id" in df.columns and df["intent_id"].notna().all()

    log = []
    errs = collections.Counter()
    for r in df.itertuples():
        graw = gold_raw(r.gold_sql, a.db)
        grow = norm(graw)
        gord = has_order(r.gold_sql)
        pred = llm._clean(str(getattr(r, "pred_sql", "") or ""))
        prow = None
        strict = relaxed = ordered = False
        reason = ""
        try:
            praw = safety.run(pred, a.db, max_rows=10**6)[1]
            prow = norm(praw)
            strict = prow == grow
            relaxed = strict or relaxed_ok(prow, grow)
            ordered = strict and ((nlist(praw) == nlist(graw)) if gord else True)
            if not strict:
                reason = "WRONG_RESULT (format only: relaxed match)" if relaxed else "WRONG_RESULT"
        except Exception as e:
            reason = type(e).__name__ + ": " + str(e)[:160]
        if reason:
            errs[reason.split("\n")[0][:70]] += 1

        log.append(
            dict(
                language=r.language,
                intent_type=r.intent_type,
                difficulty=r.difficulty,
                intent_id=getattr(r, "intent_id", None),
                template_seen_in_train=(skeleton(r.gold_sql) in train_sk),
                correct=strict,
                relaxed=relaxed,
                with_order=ordered,
                reason=reason,
                question=r.question,
                gold_sql=r.gold_sql,
                pred_sql=pred,
                gold_result=short(grow),
                pred_result=short(prow),
                provider="colab_local_eval",
                model=getattr(r, "model", a.pred_csv),
            )
        )

    res = pd.DataFrame(log)
    out_path = a.out or f"scored_{a.split}_{a.pred_csv}"
    res.to_csv(out_path, index=False, encoding="utf-8-sig")

    n, k = len(res), int(res.correct.sum())
    if has_intent:
        lo, hi = cluster_ci(res.correct.values, res.intent_id.values)
        how = "bootstrap over intents"
    else:
        lo, hi = wilson(k, n)
        how = "Wilson"

    print(f"\n=== SCORED REPORT: {a.pred_csv} (split={a.split}, n={n}) ===")
    print(f"STRICT execution accuracy : {frac(res.correct)}   95% CI {100 * lo:.0f}-{100 * hi:.0f}% ({how})")
    print(f"RELAXED (extra cols ok)   : {frac(res.relaxed)}")
    print(f"STRICT + row order        : {frac(res.with_order)}")
    print("\nBy language:\n" + res.groupby("language").correct.apply(frac).to_string())
    print("\nBy difficulty:\n" + res.groupby("difficulty").correct.apply(frac).to_string())
    print("\nBy template (seen vs NOVEL):")
    print(
        res.assign(t=res.template_seen_in_train.map({True: "template seen in train", False: "NOVEL template"}))
        .groupby("t")
        .correct.apply(frac)
        .to_string()
    )
    print(f"\nSaved scored log to {out_path}")


if __name__ == "__main__":
    main()