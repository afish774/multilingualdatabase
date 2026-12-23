"""Upgraded Step 0 (Section 4): RAG-Aware (Leave-One-Intent-Out) SFT Dataset Builder.
Builds:
  1. sft_train.jsonl: 2,460 train rows using Leave-One-Intent-Out E5 retrieval (50% k=3 RAG-aware + 50% k=0 zero-shot
     so one QLoRA adapter masters BOTH k=0 zero-shot and k=3 retrieval-augmented SQL generation without overfitting!).
  2. sft_val.jsonl: 336 validation rows for step-by-step validation loss & early stopping.
  3. colab_eval_questions.jsonl: All 285 eval questions (80 val + 160 test + 40 challenge + 5 user_challenge)
     pre-packaged with BOTH k=0 messages and k=3 E5-retrieved messages.
"""
import json, sqlite3
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

SCHEMA = open("schema_prompt.txt", encoding="utf-8").read().strip()


def _values(db="zudio.db"):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = []
    for col in ["state", "city", "category", "clothing_type", "month", "store_type"]:
        vals = [r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM zudio_sales ORDER BY 1")]
        out.append(f"{col}: " + ", ".join(vals))
    con.close()
    return "\n".join(out)


COMPACT_SYSTEM = (
    "You translate a user question (English, Hindi, Arabic, Malayalam, or Manglish) into ONE read-only SQLite SELECT query.\n"
    "Core rules:\n"
    "1. Output ONLY the SQL query (no markdown, no explanation); use only the tables/columns below.\n"
    "2. Column values are in English (translate place names, months, categories, and clothing types to the valid values below).\n"
    "3. 'revenue' = SUM(revenue); 'profit' = SUM(sales_profit); 'number of sales' = COUNT(*); 'quantity/units sold' = SUM(quantity).\n"
    "4. Ranking/HAVING queries return label column(s) + measure. Top N sales list queries return: sale_id, order_date, state, city, clothing_type, revenue.\n"
    "5. If a place/category/month is not in the valid values, output: SELECT 'UNKNOWN_VALUE: <value>' AS message;\n\n"
    "Valid values:\n" + _values() + "\n\n" + SCHEMA
)


def make_msg(question: str, examples: list[tuple[str, str]], gold_sql: str | None = None):
    if examples:
        ex_str = "\n\n".join(f"Question: {q}\nSQL: {s}" for q, s in examples)
        user_content = f"Similar solved examples:\n\n{ex_str}\n\nNow answer this one.\nQuestion: {question}\nSQL:"
    else:
        user_content = f"Question: {question}\nSQL:"

    msgs = [
        {"role": "system", "content": COMPACT_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    if gold_sql is not None:
        msgs.append({"role": "assistant", "content": gold_sql.strip()})
    return msgs


def main():
    df = pd.read_csv("zudio_multilingual_text_to_sql_dataset.csv")
    assert set(df["split"].unique()) == {"train", "validation", "test"}, "Unexpected splits!"

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)

    print("Encoding train questions with intfloat/multilingual-e5-small on CPU...")
    embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    train_q = train_df["question"].tolist()
    train_emb = embedder.encode(["query: " + x for x in train_q], normalize_embeddings=True, show_progress_bar=False)

    def retrieve_k(q_emb, k: int = 3, exclude_intent: str | None = None) -> list[tuple[str, str]]:
        if k <= 0:
            return []
        sims = train_emb @ q_emb
        order = np.argsort(-sims)
        out: list[tuple[str, str]] = []
        seen_intents: set[str] = set()
        if exclude_intent:
            seen_intents.add(exclude_intent)
        for idx in order:
            r = train_df.iloc[int(idx)]
            iid = str(r["intent_id"])
            if iid in seen_intents:
                continue  # Leave-One-Intent-Out prevents target SQL leakage!
            seen_intents.add(iid)
            out.append((str(r["question"]), str(r["query"])))
            if len(out) == k:
                break
        return out

    # 1. Build sft_train.jsonl:
    #    Alternate k=3 (Leave-One-Intent-Out RAG) and k=0 (Zero-Shot) across rows so the adapter
    #    learns both zero-shot domain rules AND how to use retrieved examples without template memorization!
    with open("sft_train.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(train_df.itertuples()):
            use_k = 3 if (i % 2 == 0) else 0
            exs = retrieve_k(train_emb[i], k=use_k, exclude_intent=str(r.intent_id))
            f.write(json.dumps({"messages": make_msg(r.question, exs, r.query)}, ensure_ascii=False) + "\n")

    # 2. Build sft_val.jsonl (50% k=3, 50% k=0 for accurate validation loss tracking)
    val_emb = embedder.encode(["query: " + x for x in val_df["question"].tolist()], normalize_embeddings=True, show_progress_bar=False)
    with open("sft_val.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(val_df.itertuples()):
            use_k = 3 if (i % 2 == 0) else 0
            exs = retrieve_k(val_emb[i], k=use_k, exclude_intent=None)
            f.write(json.dumps({"messages": make_msg(r.question, exs, r.query)}, ensure_ascii=False) + "\n")

    # 3. Build colab_eval_questions.jsonl with BOTH messages_k0 and messages_k3
    val_80 = df[df["split"] == "validation"].groupby("language", group_keys=False).sample(20, random_state=0)
    test_160 = df[df["split"] == "test"].groupby("language", group_keys=False).sample(40, random_state=0)
    chal_40 = pd.read_csv("challenge_set.csv")
    uchal_5 = pd.read_csv("challenge_set_2.csv")

    eval_bundles = [
        ("validation", val_80),
        ("test", test_160),
        ("challenge", chal_40),
        ("user_challenge", uchal_5),
    ]

    total_eval = 0
    with open("colab_eval_questions.jsonl", "w", encoding="utf-8") as f:
        for split_name, sub_df in eval_bundles:
            q_list = sub_df["question"].tolist()
            q_embs = embedder.encode(["query: " + x for x in q_list], normalize_embeddings=True, show_progress_bar=False)
            for idx, r in enumerate(sub_df.itertuples()):
                exs_k3 = retrieve_k(q_embs[idx], k=3, exclude_intent=None)
                rec = {
                    "eval_split": split_name,
                    "language": r.language,
                    "intent_id": getattr(r, "intent_id", None),
                    "intent_type": r.intent_type,
                    "difficulty": r.difficulty,
                    "question": r.question,
                    "gold_sql": r.query,
                    "messages_k0": make_msg(r.question, []),
                    "messages_k3": make_msg(r.question, exs_k3),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_eval += 1

    print(f"Compact system prompt length : {len(COMPACT_SYSTEM)} chars (~{len(COMPACT_SYSTEM)//3.5:.0f} tokens)")
    print(f"Wrote sft_train.jsonl        : {len(train_df)} rows (50% k=3 Leave-One-Intent-Out RAG + 50% k=0 Zero-Shot)")
    print(f"Wrote sft_val.jsonl          : {len(val_df)} rows (validation split for EarlyStoppingCallback)")
    print(f"Wrote colab_eval_questions.jsonl: {total_eval} rows (pre-computed with both k=0 and k=3 E5 retrieval!)")


if __name__ == "__main__":
    main()