"""Paired comparison of two runs on the SAME questions (for example retrieval on vs off, or Groq vs local model).
    python compare_runs.py run_A.csv run_B.csv [--col correct]
Shows which questions flipped, and an exact McNemar p-value on the flips.
With few flips the p-value is never small: report the counts, not just the percentages."""
import argparse, math
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--col", default="correct", help="correct (strict) | relaxed | with_order")
x = ap.parse_args()
A = pd.read_csv(x.a); B = pd.read_csv(x.b)
key = ["language", "question"]
m = A[key + [x.col]].merge(B[key + [x.col]], on=key, suffixes=("_A", "_B"))
if len(m) != len(A) or len(m) != len(B):
    print(f"WARNING: only {len(m)} questions are in both files (A has {len(A)}, B has {len(B)}); comparing those only.")
a, b = m[f"{x.col}_A"].astype(bool), m[f"{x.col}_B"].astype(bool)
both, only_a, only_b, none = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
n = only_a + only_b
p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n)
print(f"metric={x.col}   A={x.a}   B={x.b}   questions={len(m)}")
print(f"A correct: {int(a.sum())}   B correct: {int(b.sum())}")
print(f"both right {both} | only A right {only_a} | only B right {only_b} | both wrong {none}")
print(f"exact McNemar p-value on the {n} flipped questions: {p:.3f}")
for tag, mask in (("only A right", a & ~b), ("only B right", ~a & b)):
    if mask.any():
        print(f"\n{tag}:")
        for r in m[mask].itertuples(): print(f"  [{r.language}] {str(r.question)[:90]}")
