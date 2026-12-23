"""Execution-accuracy evaluation. Usage:
  python evaluate.py --split test --mode baseline
  python evaluate.py --split test --mode llm --backend e5 --per-lang 40 --k 6 --delay 0.5
Metrics (all compare query RESULTS, not SQL text):
  strict   = same rows (row order ignored, numbers rounded to 2 decimals, column order and count must match)  <- headline
  relaxed  = every gold column is present in the prediction (any position); extra columns are forgiven
  +order   = strict, and for gold queries with ORDER BY the row order must match too"""
import argparse, os, time, collections, datetime, sqlite3
import pandas as pd
import safety
from retrieval import Retriever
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
    ap.add_argument("--split", default="validation")
    ap.add_argument("--mode", default="baseline")
    ap.add_argument("--backend", default="tfidf")
    ap.add_argument("--per-lang", type=int, default=0)
    ap.add_argument("--db", default="zudio.db")
    ap.add_argument("--csv", default="zudio_multilingual_text_to_sql_dataset.csv")
    ap.add_argument(
        "--train-csv",
        default="zudio_multilingual_text_to_sql_dataset.csv",
        help="dataset used for the train-skeleton breakdown (seen vs novel query templates)",
    )
    ap.add_argument("--k", type=int, default=6, help="retrieved examples; 0 = no retrieval (ablation)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds to wait between uncached cloud LLM calls")
    ap.add_argument("--out", default="", help="per-question log CSV (default: eval_<split>_<mode>_k<k>.csv)")
    a = ap.parse_args()
    out_path = a.out or f"eval_{a.split}_{a.mode}_k{a.k}.csv"
    ret = Retriever(backend=a.backend)
    df = pd.read_csv(a.csv)
    df = df[df.split == a.split]
    has_intent = "intent_id" in df.columns
    if a.per_lang:
        df = df.groupby("language", group_keys=False).sample(a.per_lang, random_state=0)

    provider = model = "none (baseline)"
    if a.mode == "llm":
        import pipeline, llm
        provider, model = llm.get_active_provider_and_model()

    try:
        tr = pd.read_csv(a.train_csv)
        train_sk = {skeleton(q) for q in tr[tr.split == "train"]["query"].unique()}
    except Exception:
        train_sk = set()

    total_q = len(df)
    print(f"Starting evaluation: {total_q} questions | split={a.split} | mode={a.mode} | provider={provider} ({model}) | k={a.k}", flush=True)

    log = []
    errs = collections.Counter()
    for idx, r in enumerate(df.itertuples(), 1):
        t0 = time.time()
        graw = gold_raw(r.query, a.db)
        grow = norm(graw)
        gord = has_order(r.query)
        pred = prow = None
        strict = relaxed = ordered = False
        reason = ""
        row_prov, row_mod = provider, model
        try:
            if a.mode == "llm":
                t_call = time.time()
                out = pipeline.answer(r.question, ret, a.db, k=a.k)
                call_dt = time.time() - t_call
                row_prov, row_mod = llm.get_active_provider_and_model()
                pred = out["sql"]
                if a.delay and call_dt > 0.25:
                    time.sleep(a.delay)
                if "error" in out:
                    raise RuntimeError("SQL_ERROR: " + out["error"])
            else:
                pred = ret.search(r.question, k=1)[0][2]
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

        elapsed = time.time() - t0
        status = "PASS" if strict else ("RELAXED" if relaxed else "FAIL")
        print(f"  [{idx}/{total_q}] [{r.language}] {status} ({elapsed:.1f}s) [{row_mod}] - {str(r.question)[:50]}", flush=True)

        log.append(
            dict(
                language=r.language,
                intent_type=r.intent_type,
                difficulty=r.difficulty,
                intent_id=(r.intent_id if has_intent else None),
                template_seen_in_train=(skeleton(r.query) in train_sk) if train_sk else None,
                correct=strict,
                relaxed=relaxed,
                with_order=ordered,
                reason=reason,
                question=r.question,
                gold_sql=r.query,
                pred_sql=pred,
                gold_result=short(grow),
                pred_result=short(prow),
                provider=row_prov,
                model=row_mod,
            )
        )
    res = pd.DataFrame(log)
    res.to_csv(out_path, index=False, encoding="utf-8-sig")

    n, k = len(res), int(res.correct.sum())
    if has_intent and res.intent_id.notna().all():
        lo, hi = cluster_ci(res.correct.values, res.intent_id.values)
        how = "bootstrap over intents"
    else:
        lo, hi = wilson(k, n)
        how = "Wilson"
    models_used = dict(res["model"].value_counts()) if "model" in res.columns else model
    print(f"\nRUN: {datetime.datetime.now():%Y-%m-%d %H:%M}  split={a.split}  mode={a.mode}  backend={a.backend}  k={a.k}  n={n}")
    print(f"     provider={provider}  models_used={models_used}  cache={'off' if os.getenv('LLM_CACHE') == '0' else 'on'}")
    print(f"\nSTRICT execution accuracy : {frac(res.correct)}   95% CI {100 * lo:.0f}-{100 * hi:.0f}% ({how})")
    print(f"RELAXED (extra cols ok)   : {frac(res.relaxed)}")
    print(f"STRICT + row order        : {frac(res.with_order)}")
    print("\nBy language:\n" + res.groupby("language").correct.apply(frac).to_string())
    print("\nBy difficulty:\n" + res.groupby("difficulty").correct.apply(frac).to_string())
    print("\nBy intent type:\n" + res.groupby("intent_type").correct.apply(frac).to_string())
    if res.template_seen_in_train.notna().all():
        print("\nBy template (is the gold query's skeleton also in the train set?):")
        print(
            res.assign(t=res.template_seen_in_train.map({True: "template seen in train", False: "NOVEL template"}))
            .groupby("t")
            .correct.apply(frac)
            .to_string()
        )
    if has_intent and res.intent_id.notna().all():
        g = res.groupby("intent_id").correct.all()
        print(f"\nIntents with ALL evaluated variants correct: {int(g.sum())}/{len(g)}")
    bad = res[~res.correct]
    if len(bad):
        print(f"\nFailure reasons: {dict(errs)}")
        print(f"\n===== ALL {len(bad)} FAILURES =====")
        for i, f in enumerate(bad.itertuples(), 1):
            print(f"\n[{i}] {f.language} | {f.intent_type} | {f.difficulty} | {f.reason}")
            print(f"Q    : {f.question}")
            print(f"GOLD : {f.gold_sql}\n       -> {f.gold_result}")
            print(f"PRED : {f.pred_sql}\n       -> {f.pred_result}")
    print(f"\nPer-question log saved to {out_path}")


if __name__ == "__main__":
    main()