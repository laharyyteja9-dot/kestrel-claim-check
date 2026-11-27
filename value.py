"""Money-based queue order. The estimate is over-confident at the top (see EVIDENCE.md): use it to ORDER, not to quote."""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from features import LABEL_LAG
from scoring import fit, final_score

def calibrator(a, X):
    """Learn score -> rough fraud chance, only from months each model had not seen."""
    s_all, y_all = [], []
    for s in pd.date_range('2025-07-01', '2026-06-01', freq='MS'):
        tr = (a.t < s) & a.is_fraud.notna()
        tg = (a.t >= s) & (a.t < s + pd.offsets.MonthBegin(1)) & a.is_fraud.notna()
        s_all.append(final_score(a, X, tr, tg)); y_all.append(a.is_fraud[tg].values)
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(np.concatenate(s_all), np.concatenate(y_all))

def worth(cal, score, amount):
    p = cal.predict(np.atleast_1d(score))
    return p * amount - (1 - p) * 380
