"""Audit the dataset BEFORE trusting any accuracy number.
    python audit_dataset.py [--csv zudio_multilingual_text_to_sql_dataset.csv] [--db zudio.db]
Checks: split sizes, leakage between splits, template overlap (how much of the test is slot-filling),
gold SQL validity, degenerate gold results, language/script mix-ups, duplicates."""
import argparse, re, sqlite3, collections, sys
import pandas as pd
from evalutil import norm, skeleton

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="zudio_multilingual_text_to_sql_dataset.csv")
ap.add_argument("--db", default="zudio.db")
a = ap.parse_args()
df = pd.read_csv(a.csv)
need = ["split", "intent_id", "question", "query", "language", "intent_type", "difficulty"]
if [c for c in need if c not in df.columns]: sys.exit(f"Missing columns: {[c for c in need if c not in df.columns]}")
hard, warn = [], []
def sec(t): print(f"\n== {t}")
def sqlnorm(s): return re.sub(r"\s+", " ", str(s).strip().rstrip(";")).lower()
df["_sql"] = df["query"].map(sqlnorm)

sec("1. Split sizes")
print(df.groupby("split").agg(rows=("question", "size"), intents=("intent_id", "nunique")).to_string())
print(pd.crosstab(df.language, df.split).to_string())

sec("2. Leakage between splits (must be zero)")
for name, col in (("intent_id", "intent_id"), ("question text", "question"), ("gold SQL text", "_sql")):
    ns = df.groupby(col).split.nunique(); bad = ns[ns > 1]
    print(f"{name:14s}: {len(bad)} shared across splits")
    if len(bad): hard.append(f"{len(bad)} {name} values appear in more than one split")

sec("3. Template overlap (how much of the evaluation is just filling in new values)")
train = df[df.split == "train"].drop_duplicates("intent_id"); train_sk = set(train["query"].map(skeleton))
for sp in [s for s in df.split.unique() if s != "train"]:
    d = df[df.split == sp].drop_duplicates("intent_id"); seen = d["query"].map(lambda q: skeleton(q) in train_sk)
    print(f"{sp}: {int(seen.sum())}/{len(d)} distinct gold queries ({100 * seen.mean():.0f}%) have the same skeleton as a train query")
    print((d.assign(seen=seen).groupby("intent_type").seen.mean() * 100).round(0).astype(int).astype(str).add("%").to_string())
print("High percentages mean test accuracy mostly measures slot-filling on seen templates. Report the NOVEL-template accuracy separately.")

sec("4. Gold SQL validity and degenerate results")
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
errs, empty, const, results = [], [], [], collections.defaultdict(list)
for iid, sql in df.drop_duplicates("intent_id")[["intent_id", "query"]].itertuples(index=False):
    try: rows = con.execute(sql).fetchall()
    except Exception as e: errs.append((iid, str(e)[:100])); continue
    if not rows or all(v is None for r in rows for v in r): empty.append(iid); continue
    if len(rows) >= 2:
        for j in range(len(rows[0])):
            col = [r[j] for r in rows]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in col) and len({round(v, 6) for v in col}) == 1:
                const.append((iid, j)); break
    results[str(norm(rows))].append(iid)
print(f"gold SQL that fails to run          : {len(errs)}")
print(f"gold SQL with empty / all-NULL result: {len(empty)}")
print(f"results with a constant numeric column across rows (e.g. profit margin always 0.4): {len(const)}")
coll = [v for v in results.values() if len(v) > 1]
print(f"groups of different intents with identical results: {len(coll)}  (a wrong query can pass by coincidence here)")
for iid, e in errs[:5]: print("   ERROR intent", iid, e)
if errs: hard.append(f"{len(errs)} gold queries do not run")
if empty: warn.append(f"{len(empty)} gold queries return nothing useful")
if const: warn.append(f"{len(const)} gold results contain a constant numeric column (degenerate metric)")
if coll: warn.append(f"{len(coll)} result collisions between intents")

sec("5. Consistency")
inc = df.groupby("intent_id")["_sql"].nunique(); inc = inc[inc > 1]
print(f"intents whose rows have different gold SQL: {len(inc)}")
if len(inc): hard.append(f"{len(inc)} intents have inconsistent gold SQL")
dup = df.duplicated(["language", "question"]).sum()
print(f"duplicate (language, question) rows: {dup}")
if dup: warn.append(f"{dup} duplicate questions")

sec("6. Language / script sanity")
RANGES = {"HI": (0x0900, 0x097F), "AR": (0x0600, 0x06FF), "ML": (0x0D00, 0x0D7F)}
def share(text, lo, hi):
    letters = [c for c in str(text) if c.isalpha()]
    return sum(lo <= ord(c) <= hi for c in letters) / len(letters) if letters else 0
flag = 0
for r in df.itertuples():
    if r.language in RANGES: ok = share(r.question, *RANGES[r.language]) >= 0.5
    elif r.language in ("EN", "ML_roman"): ok = share(r.question, 0, 0x24F) >= 0.9
    else: continue
    if not ok:
        flag += 1
        if flag <= 5: print("   suspicious:", r.language, str(r.question)[:70])
print(f"rows whose script does not match the language label: {flag}")
if flag: warn.append(f"{flag} rows with a language/script mismatch")

print("\n" + "=" * 60)
print("HARD FAILURES (fix before evaluating):" if hard else "No hard failures.")
for h in hard: print("  -", h)
print("WARNINGS (document in the README):" if warn else "No warnings.")
for w in warn: print("  -", w)
sys.exit(1 if hard else 0)
