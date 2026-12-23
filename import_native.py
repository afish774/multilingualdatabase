"""Turn native-speaker questions into an evaluation CSV that evaluate.py can read.
Input  native_questions.csv (UTF-8) with columns: language, question, gold_sql   (optional: notes)
        language is one of HI, AR, ML, ML_roman, EN
Checks each row: valid language, no duplicates, gold SQL is SELECT-only, runs, and returns real data.
Output native_challenge_set.csv  (split=native, intent_type=native_phrasing, difficulty=unrated)
Usage:
    python import_native.py [--in native_questions.csv] [--out native_challenge_set.csv] [--db zudio.db]
    python evaluate.py --split native --csv native_challenge_set.csv --mode llm --backend e5 --delay 2"""
import argparse, sys, collections
import pandas as pd
import safety

LANGS = {"HI", "AR", "ML", "ML_roman", "EN"}
ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", default="native_questions.csv")
ap.add_argument("--out", default="native_challenge_set.csv")
ap.add_argument("--db", default="zudio.db")
a = ap.parse_args()

df = pd.read_csv(a.inp, encoding="utf-8-sig")
missing = {"language", "question", "gold_sql"} - set(df.columns)
if missing: sys.exit(f"Missing columns: {sorted(missing)}")

good, problems, seen = [], [], set()
for i, r in enumerate(df.itertuples(), start=2):          # start=2: row number as shown in a spreadsheet
    if pd.isna(r.language) or pd.isna(r.question) or pd.isna(r.gold_sql):
        problems.append((i, "empty language, question or gold_sql")); continue
    lang, q, sql = str(r.language).strip(), str(r.question).strip(), str(r.gold_sql).strip()
    if lang not in LANGS:
        problems.append((i, f"language must be one of {sorted(LANGS)}, got {lang!r}")); continue
    if (lang, q) in seen:
        problems.append((i, "duplicate question")); continue
    seen.add((lang, q))
    try:
        cols, rows = safety.run(sql, a.db, max_rows=10**6)
    except Exception as e:
        problems.append((i, f"gold SQL failed: {str(e)[:150]}")); continue
    if not rows or all(v is None for row in rows for v in row):
        problems.append((i, "gold SQL returns no data, so the question would not test anything")); continue
    good.append(dict(language=lang, question=q, query=sql, split="native",
                     intent_type="native_phrasing", difficulty="unrated"))

if good: pd.DataFrame(good).to_csv(a.out, index=False, encoding="utf-8-sig")
print(f"{len(good)} valid rows -> {a.out}" if good else "No valid rows written.")
print("Per language:", dict(collections.Counter(g["language"] for g in good)))
if problems:
    print(f"\n{len(problems)} rows need fixing (row numbers as in the spreadsheet, header = row 1):")
    for i, msg in problems: print(f"  row {i}: {msg}")
