"""Shared helpers for evaluate.py, audit_dataset.py and compare_runs.py."""
import re, math
import numpy as np, pandas as pd, sqlglot
from sqlglot import exp

def cell(c):
    """Canonical cell: numbers -> float rounded to 2 decimals (so 509 == 509.0); everything else unchanged."""
    if isinstance(c, bool): return c
    if isinstance(c, (int, float)): return round(float(c), 2)
    return c
def nlist(rows): return [tuple(cell(c) for c in r) for r in rows]          # keeps the row order
def _key(t): return tuple(map(str, t))
def norm(rows): return sorted(nlist(rows), key=_key)                        # order-insensitive form

def relaxed_ok(prows, grows):
    """Both arguments are norm()'d. True if every gold column appears in the prediction (any position, extra
    prediction columns allowed) and the rows still line up. Missing columns are NOT forgiven."""
    if len(prows) != len(grows): return False
    if not grows: return True
    ng, npd = len(grows[0]), (len(prows[0]) if prows else 0)
    gcols = [sorted(map(str, (r[j] for r in grows))) for j in range(ng)]
    pcols = [sorted(map(str, (r[j] for r in prows))) for j in range(npd)]
    used, mapping = set(), []
    for gc in gcols:
        j = next((j for j in range(npd) if j not in used and pcols[j] == gc), None)
        if j is None: return False
        used.add(j); mapping.append(j)
    proj = sorted((tuple(r[j] for j in mapping) for r in prows), key=_key)
    return proj == grows

def has_order(sql):
    try: return bool(sqlglot.parse_one(sql, read="sqlite").args.get("order"))
    except Exception: return False

def skeleton(sql):
    """SQL with every literal replaced by '?'. Two queries with the same skeleton differ only in their values
    (for example Karnataka vs Kerala), so a match means the question is mostly slot-filling."""
    try:
        t = sqlglot.parse_one(sql, read="sqlite")
        for lit in list(t.find_all(exp.Literal)): lit.replace(exp.Placeholder())
        return t.sql(dialect="sqlite").lower()
    except Exception:
        return re.sub(r"'[^']*'|\b\d+(\.\d+)?\b", "?", re.sub(r"--.*", "", sql)).lower().strip()

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

def cluster_ci(correct, groups, B=2000, seed=0):
    """95% interval from resampling whole intents (the 12 variants of one intent are not independent)."""
    agg = pd.DataFrame({"c": np.asarray(correct, dtype=float), "g": groups}).groupby("g").c.agg(["sum", "count"])
    s, n = agg["sum"].to_numpy(), agg["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (B, len(s)))
    means = s[idx].sum(1) / n[idx].sum(1)
    return tuple(np.percentile(means, [2.5, 97.5]) / 1.0)
