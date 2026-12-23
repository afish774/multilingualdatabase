"""Master 6-System Benchmark Scorer & Comparison Table Generator.
Scores all 4 Colab Qwen2.5-3B prediction files (Base k=0, Base k=3, QLoRA k=0, QLoRA k=3)
against zudio.db and compares them side-by-side with Nearest-Train Baseline and Groq 120B Teacher.
Usage:
    python compare_all_systems.py
"""
import os, sqlite3
import pandas as pd
import safety, llm
from evalutil import norm, nlist, relaxed_ok, has_order, skeleton, cluster_ci, wilson


def gold_raw(sql, db="zudio.db"):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    r = con.execute(sql).fetchall()
    con.close()
    return r


def score_colab_df(df: pd.DataFrame, train_sk: set[str], db="zudio.db") -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        graw = gold_raw(r.gold_sql, db)
        grow = norm(graw)
        gord = has_order(r.gold_sql)
        pred = llm._clean(str(getattr(r, "pred_sql", "") or ""))
        strict = relaxed = ordered = False
        try:
            praw = safety.run(pred, db, max_rows=10**6)[1]
            prow = norm(praw)
            strict = prow == grow
            relaxed = strict or relaxed_ok(prow, grow)
            ordered = strict and ((nlist(praw) == nlist(graw)) if gord else True)
        except Exception:
            pass
        rows.append(
            dict(
                language=r.language,
                intent_id=getattr(r, "intent_id", None),
                intent_type=r.intent_type,
                difficulty=r.difficulty,
                template_seen_in_train=(skeleton(r.gold_sql) in train_sk),
                correct=strict,
                relaxed=relaxed,
                with_order=ordered,
                question=r.question,
                gold_sql=r.gold_sql,
                pred_sql=pred,
            )
        )
    return pd.DataFrame(rows)


def fmt_pct(s: pd.Series) -> str:
    if len(s) == 0:
        return "N/A"
    k, n = int(s.sum()), len(s)
    return f"{k}/{n} ({100 * k / n:.1f}%)"


def summarize_run(name: str, res: pd.DataFrame) -> dict:
    n, k = len(res), int(res["correct"].sum())
    if "intent_id" in res.columns and res["intent_id"].notna().all():
        lo, hi = cluster_ci(res["correct"].values, res["intent_id"].values)
    else:
        lo, hi = wilson(k, n)
    novel = res[~res["template_seen_in_train"]]["correct"]
    seen = res[res["template_seen_in_train"]]["correct"]
    by_lang = {lang: fmt_pct(grp["correct"]) for lang, grp in res.groupby("language")}
    return {
        "System": name,
        "Strict (95% CI)": f"{k}/{n} ({100*k/n:.1f}%) [{100*lo:.0f}-{100*hi:.0f}%]",
        "NOVEL Templates": fmt_pct(novel),
        "Seen Templates": fmt_pct(seen),
        "Strict+Order": fmt_pct(res["with_order"]),
        "EN": by_lang.get("EN", "-"),
        "HI": by_lang.get("HI", "-"),
        "AR": by_lang.get("AR", "-"),
        "ML": by_lang.get("ML", "-"),
    }


def main():
    tr = pd.read_csv("zudio_multilingual_text_to_sql_dataset.csv")
    train_sk = {skeleton(q) for q in tr[tr["split"] == "train"]["query"].unique()}

    colab_files = [
        ("1. Qwen2.5-3B Base (k=0)", "qwen3b_base_k0_preds.csv"),
        ("2. Qwen2.5-3B Base + E5 (k=3)", "qwen3b_base_k3_preds.csv"),
        ("3. Qwen2.5-3B QLoRA (k=0)", "qwen3b_lora_k0_preds.csv"),
        ("4. Qwen2.5-3B QLoRA + E5 (k=3)", "qwen3b_lora_k3_preds.csv"),
    ]

    for split in ["validation", "test", "challenge", "user_challenge"]:
        summary_rows = []
        for label, fname in colab_files:
            if not os.path.exists(fname):
                continue
            raw_df = pd.read_csv(fname)
            sub_df = raw_df[raw_df["eval_split"] == split].copy()
            if sub_df.empty:
                continue
            scored = score_colab_df(sub_df, train_sk)
            out_name = f"scored_{split}_{fname}"
            scored.to_csv(out_name, index=False, encoding="utf-8-sig")
            summary_rows.append(summarize_run(label, scored))

        # Also include existing Groq 120B logs if present
        groq_map = {
            "validation": [("5. Groq gpt-oss-120b (k=0)", "eval_validation_llm_k0.csv"), ("6. Groq gpt-oss-120b + E5 (k=6)", "eval_validation_llm_k6.csv")],
            "test": [("5. Groq gpt-oss-120b (k=0)", "eval_test_llm_k0.csv"), ("6. Groq gpt-oss-120b + E5 (k=6)", "eval_test_llm_k6.csv")],
            "challenge": [("6. Groq gpt-oss-120b + E5 (k=6)", "eval_challenge_llm_k6.csv")],
            "user_challenge": [("6. Groq gpt-oss-120b + E5 (k=6)", "eval_user_challenge_llm_k6.csv")],
        }
        for label, gfile in groq_map.get(split, []):
            if os.path.exists(gfile):
                gdf = pd.read_csv(gfile)
                summary_rows.append(summarize_run(label, gdf))

        if summary_rows:
            print(f"\n=========================================================================")
            print(f"BENCHMARK COMPARISON TABLE — SPLIT: {split.upper()}")
            print(f"=========================================================================")
            sdf = pd.DataFrame(summary_rows)
            try:
                print(sdf.to_markdown(index=False))
            except Exception:
                print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()