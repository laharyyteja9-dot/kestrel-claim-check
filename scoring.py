import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from features import load, build
def rule(a, X):
    flag = (X.partner_age_days < 365) & (a.claim_amount_inr < 2000) & (a.partner_inspected == 'N')
    return flag*1000 + X.partner_claims_30d
def pct(values, ref):   # position of each value among reference (training-time) values, 0..1
    ref = np.sort(np.asarray(ref)); v = np.asarray(values)
    return (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2*len(ref))
def fit(X, y, mask):
    return RandomForestClassifier(500, min_samples_leaf=5, max_features='sqrt', random_state=0, n_jobs=-1).fit(X[mask], y[mask])
def scores(a, X, train, target):
    m = fit(X, a.is_fraud, train); r = rule(a, X)
    p = m.predict_proba(X[target])[:,1]
    # fixed 50/50, weights NOT tuned. Reference = the training claims, so one claim can be scored alone.
    ref_p = m.predict_proba(X[train])[:,1]
    mix = .5*pct(p, ref_p) + .5*pct(r[target], r[train])
    return {'forest': p, 'rule': r[target].values.astype(float), 'mix': mix}

def final_score(a, X, train, target, model=None):
    """Submitted score: a claim ranks high if EITHER the forest or the new-fraud rule ranks it high."""
    m = model or fit(X, a.is_fraud, train); r = rule(a, X)
    fp = pct(m.predict_proba(X[target])[:,1], m.predict_proba(X[train])[:,1])
    rp = np.where(r[target] >= 1000, pct(r[target], r[train]), 0)
    return (np.maximum(fp, rp) + 0.001*fp) / 1.001
