"""Check that the dataset's gold SQL follows the output conventions stated in the prompt.
Run BEFORE trusting the prompt rules:
    python check_conventions.py [--csv zudio_multilingual_text_to_sql_dataset.csv]
Convention 1: ranking queries (ORDER BY ... LIMIT) return label + measure (2+ columns).
Convention 2: percentage queries (x100) are rounded to 2 decimals."""
import argparse, re, collections
import pandas as pd, sqlglot
from sqlglot import exp

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="zudio_multilingual_text_to_sql_dataset.csv")
a = ap.parse_args()
df = pd.read_csv(a.csv)
q = df.drop_duplicates("intent_id")[["intent_id", "query"]]      # one row per verified query
rank = collections.Counter(); rank_bad = []
pct = collections.Counter(); pct_bad = []; skipped = 0
for r in q.itertuples():
    try:
        t = sqlglot.parse_one(r.query, read="sqlite")
    except Exception:
        skipped += 1; continue
    if not isinstance(t, exp.Select):
        skipped += 1; continue
    if t.args.get("order") and t.args.get("limit"):
        ncol = len(t.expressions)
        rank["2+ columns" if ncol >= 2 else "1 column"] += 1
        if ncol == 1: rank_bad.append(r.query)
    if re.search(r"100(\.0)?\s*\*|\*\s*100(\.0)?\b", r.query):
        has_round = bool(re.search(r"ROUND\(.*,\s*2\s*\)", r.query, re.S | re.I))
        pct["x100 and ROUND(,2)" if has_round else "x100, no ROUND(,2)"] += 1
        if not has_round: pct_bad.append(r.query)
print(f"{len(q)} distinct gold queries checked ({skipped} skipped: not a plain SELECT or unparsable)\n")
print("Ranking queries (ORDER BY + LIMIT):", dict(rank) or "none found")
print("Percentage queries (x100):          ", dict(pct) or "none found")
for title, bad in (("Ranking queries returning only 1 column", rank_bad), ("Percentage queries without ROUND(,2)", pct_bad)):
    if bad:
        print(f"\n{title} (showing up to 5 of {len(bad)}):")
        for s in bad[:5]: print("  ", s)
print("\nIf nearly all ranking queries have 2+ columns and all x100 queries use ROUND(,2), the prompt rules match the data.\n"
      "If not, change the prompt rules to match the data, or fix the outlier gold queries.")
