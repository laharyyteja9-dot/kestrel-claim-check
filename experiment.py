import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from features import load, build
a = load(); X = build(a); y = a.is_fraud
models = {
 'logreg':  lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
 'forest':  lambda: RandomForestClassifier(500, min_samples_leaf=5, max_features='sqrt', random_state=0, n_jobs=-1)}
res = []
months = ['2026-01','2026-02','2026-03','2026-04','2026-05','2026-06']
for m in months:
    start = pd.Timestamp(m + '-01'); end = start + pd.offsets.MonthBegin(1)
    te = (a.t >= start) & (a.t < end) & y.notna()
    for lag in (0, 30):
        tr = (a.t < start - pd.Timedelta(days=lag)) & y.notna()
        scores = {k: v().fit(X[tr], y[tr]).predict_proba(X[te])[:,1] for k, v in models.items()}
        scores['rule_past_fraud_then_amount'] = (X.partner_known_frauds*1e6 + a.claim_amount_inr)[te].values
        scores['rule_biggest_amount'] = a.claim_amount_inr[te].values
        for name, s in scores.items():
            d = pd.DataFrame({'s': s, 'y': y[te].values, 'amt': a.claim_amount_inr[te].values})
            ways = {'by_score': d.s}
            if name in models: ways['by_rupees'] = d.s*d.amt - (1-d.s)*380
            for way, key in ways.items():
                top = d.loc[key.sort_values(ascending=False).index[:40]]
                res.append(dict(month=m, gap=lag, model=name, rank=way, n=len(d), frauds=int(d.y.sum()),
                  ap=ap(d.y, d.s), auc=auc(d.y, d.s), caught=int(top.y.sum()), wrong=int((1-top.y).sum()),
                  stopped=(top.y*top.amt).sum(), net=(top.y*top.amt).sum() - 380*(1-top.y).sum(),
                  acc_top40=((d.y==1).sum()-top.y.sum() + (1-top.y).sum()),
                  fraud_rs=(d.y*d.amt).sum(), random_net=40*(d.y*d.amt - (1-d.y)*380).mean(), random_caught=40*d.y.mean()))
r = pd.DataFrame(res); r['accuracy'] = 1 - r.acc_top40/r.n; r.to_csv('results_by_month.csv', index=False)
r['period'] = np.where(r.month >= '2026-05', 'May-Jun', 'Jan-Apr')
print(r.groupby(['period','gap','model','rank']).agg(ap=('ap','mean'), auc=('auc','mean'), frauds=('frauds','sum'), caught=('caught','sum'),
  wrong=('wrong','sum'), stopped=('stopped','sum'), net=('net','sum'), acc=('accuracy','mean'), rnd=('random_caught','sum'), rnd_net=('random_net','sum')).round(3).to_string())
print(r[(r.month>='2026-05')&(r['rank']=='by_score')][['month','gap','model','ap','caught','frauds','net']].to_string(index=False))
