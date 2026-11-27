"""Live-style test: cut-off set from the previous month's scores, claims taken in arrival order, max 40."""
import numpy as np, pandas as pd
from features import load, build
from scoring import fit, final_score
a = load(); X = build(a)
for m in ['2026-01','2026-02','2026-03','2026-04','2026-05','2026-06']:
    s = pd.Timestamp(m+'-01'); tr = (a.t < s) & a.is_fraud.notna(); model = fit(X, a.is_fraud, tr)
    prev = (a.t >= s - pd.offsets.MonthBegin(1)) & (a.t < s)
    tg = (a.t >= s) & (a.t < s + pd.offsets.MonthBegin(1)) & a.is_fraud.notna()
    cut = np.quantile(final_score(a, X, tr, prev, model), 1 - 40/750)
    q = a[tg].assign(s=final_score(a, X, tr, tg, model)); picked = q[q.s >= cut].head(40)
    c = int(picked.is_fraud.sum())
    print(m, 'reviewed', len(picked), 'caught', c, 'of', int(q.is_fraud.sum()), 'net', round((picked.is_fraud*picked.claim_amount_inr).sum() - 380*(len(picked)-c)))
