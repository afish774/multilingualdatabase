"""Error taxonomy classifier (Section 3.5).
Classifies failures from evaluate.py or compare_all_systems.py CSV logs into fine-grained SQL/semantic
error categories and prints a Category x Language Markdown table + representative examples.
Usage:
    python classify_failures.py scored_test_qwen3b_lora_k3_preds.csv scored_challenge_qwen3b_lora_k3_preds.csv
"""
import sys, re, sqlite3
import pandas as pd
import safety
from evalutil import norm


def _run_short(sql: str, db: str = "zudio.db", n: int = 3) -> str:
    if not sql or sql == "nan":
        return "None"
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = norm(con.execute(sql).fetchall())
        con.close()
        return f"{len(rows)} rows: " + repr(rows[:n])[:300]
    except Exception as e:
        return f"ERROR: {str(e)[:120]}"


def classify_row(r) -> str:
    reason = str(r.get("reason", ""))
    gold = str(r.get("gold_sql", ""))
    pred = str(r.get("pred_sql", ""))

    if "SQL_ERROR" in reason or not pred or pred == "nan":
        return "SQL_OR_INFRA_ERROR"
    try:
        safety.validate(pred)
    except Exception:
        return "SQL_OR_INFRA_ERROR"

    if "UNKNOWN_VALUE" in pred:
        return "UNKNOWN_VALUE_MISFIRE"
    if "relaxed match" in reason:
        return "EXTRA_COLUMN_RELAXED_MATCH"

    # Check unseen columns on challenge set (e.g. customer_id, staff_count)
    for unseen_col in ("customer_id", "staff_count", "selling_area_sqft", "store_open_date"):
        if unseen_col in gold and unseen_col not in pred:
            return "UNSEEN_COLUMN_OMITTED"

    # Check missing filter (e.g. 'ഇൻഡോറിലെ' -> 'Indore' dropped, or region 'West' missed)
    gold_cities_or_filters = re.findall(r"=\s*'([^']+)'", gold)
    for val in gold_cities_or_filters:
        if f"'{val}'" not in pred:
            return "LANGUAGE_SPECIFIC_FILTER_MISREAD"

    # Check wrong filter column (e.g. revenue > X instead of price > X)
    if ("WHERE price" in gold and "revenue >" in pred) or ("WHERE revenue" in gold and "price >" in pred):
        return "WRONG_FILTER_OR_METRIC_COLUMN"

    # Check wrong aggregation (e.g. SUM(quantity) vs COUNT(*) or SUM(sales_profit) vs AVG(sales_profit))
    if ("COUNT(*)" in gold and "COUNT(*)" not in pred) or ("AVG(" in gold and "AVG(" not in pred):
        return "WRONG_AGGREGATION_OR_METRIC"

    # Check extra LIMIT 1 on compare_two queries
    if r.get("intent_type") == "compare_two" and "LIMIT 1" in pred.upper() and "LIMIT 1" not in gold.upper():
        return "WRONG_ORDERING_OR_EXTRA_LIMIT"

    # Check column count / projection convention (e.g. top_sales_list 2 cols vs 6 cols, having/above_average 1 col vs 2 cols)
    gold_select = gold.upper().split("FROM")[0]
    pred_select = pred.upper().split("FROM")[0]
    if gold_select.count(",") != pred_select.count(","):
        return "WRONG_COLUMN_PROJECTION_CONVENTION"

    return "OTHER_SEMANTIC_MISMATCH"


def analyze_file(path: str):
    df = pd.read_csv(path)
    bad = df[~df["correct"]].copy()
    print(f"\n=======================================================")
    print(f"ERROR TAXONOMY: {path} ({len(bad)} failures / {len(df)} total)")
    print(f"=======================================================")
    if bad.empty:
        print("Zero failures!")
        return

    bad["error_category"] = bad.apply(classify_row, axis=1)
    ct = pd.crosstab(bad["error_category"], bad["language"], margins=True, margins_name="Total")
    print("\n### Count by Category x Language\n")
    try:
        print(ct.to_markdown())
    except Exception:
        print(ct.to_string())

    print("\n### Representative Failure Examples\n")
    for cat, grp in bad.groupby("error_category"):
        ex = grp.iloc[0]
        pred_single_line = str(ex.get("pred_sql", "")).replace("\n", " ")
        gold_res = ex["gold_result"] if "gold_result" in ex and pd.notna(ex["gold_result"]) else _run_short(str(ex.get("gold_sql", "")))
        pred_res = ex["pred_result"] if "pred_result" in ex and pd.notna(ex["pred_result"]) else _run_short(str(ex.get("pred_sql", "")))
        print(f"- **{cat}** (`{ex['language']}` | `{ex['intent_type']}` | `{ex['difficulty']}`)")
        print(f"  - **Question:** {ex['question']}")
        print(f"  - **Gold SQL:** `{ex['gold_sql']}` -> `{gold_res}`")
        print(f"  - **Pred SQL:** `{pred_single_line}` -> `{pred_res}`")


if __name__ == "__main__":
    files = sys.argv[1:] or ["eval_test_llm_k0.csv", "eval_test_llm_k6.csv"]
    for f in files:
        analyze_file(f)