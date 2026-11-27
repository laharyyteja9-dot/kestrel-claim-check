"""All figures in EVIDENCE.md. Each month is scored by a model trained only on earlier months."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from features import load, build
from scoring import fit, scores, final_score
a = load(); X = build(a); rows = []; miss = []
for m in ['2026-01','2026-02','2026-03','2026-04','2026-05','2026-06']:
    s = pd.Timestamp(m+'-01'); tr = (a.t < s) & a.is_fraud.notna()
    tg = (a.t >= s) & (a.t < s+pd.offsets.MonthBegin(1)) & a.is_fraud.notna()
    model = fit(X, a.is_fraud, tr); q = a[tg]; y = q.is_fraud.values; amt = q.claim_amount_inr.values
    S = scores(a, X, tr, tg); p = final_score(a, X, tr, tg, model)
    prev = (a.t >= s-pd.offsets.MonthBegin(1)) & (a.t < s)
    cut = np.quantile(final_score(a, X, tr, prev, model), 1-40/750)
    def top(v):
        f = np.zeros(len(y), bool); f[np.argsort(-v, kind='stable')[:40]] = True; return f
    live = np.zeros(len(y), bool); live[np.where(p >= cut)[0][:40]] = True   # q is in arrival order
    for name, flag, sc in [('Final, whole month', top(p), p), ('Final, arrival order', live, p),
                           ('Random forest', top(S['forest']), S['forest']), ('New-fraud rule', top(S['rule']), S['rule']),
                           ('All genuine', np.zeros(len(y), bool), None)]:
        tp = int((flag & (y==1)).sum()); fp = int((flag & (y==0)).sum())
        rows.append(dict(month=m, method=name, tp=tp, fp=fp, fn=int((y==1).sum())-tp, tn=int((y==0).sum())-fp,
            stopped=(amt*(flag & (y==1))).sum(), fraud_rs=(amt*y).sum(),
            ap=ap(y, sc) if sc is not None else np.nan, auc=auc(y, sc) if sc is not None else np.nan))
    f = top(p); miss.append(q.assign(flag=f, new=X.partner_age_days[tg] < 365))
r = pd.DataFrame(rows); r['period'] = np.where(r.month >= '2026-05', 'May-Jun', 'Jan-Apr')
g = r.groupby(['period','method'], sort=False).agg({**{k:'sum' for k in ['tp','fp','fn','tn','stopped','fraud_rs']}, 'ap':'mean','auc':'mean'})
n = g[['tp','fp','fn','tn']].sum(axis=1); flagged = g.tp+g.fp
g['accuracy'] = (g.tp+g.tn)/n; g['precision'] = g.tp/flagged; g['recall'] = g.tp/(g.tp+g.fn)
g['f1'] = 2*g.tp/(2*g.tp+g.fp+g.fn); g['wrong_flag_rate'] = g.fp/(g.fp+g.tn); g['p_at_40'] = g.tp/np.where(r.method.nunique(), 40*r.groupby(['period','method'],sort=False).size(), 1)
g['net'] = g.stopped - 380*g.fp; g['stopped_per_check'] = g.stopped/flagged; g['net_per_check'] = g.net/flagged
pd.set_option('display.width', 250); print(g.round(3).T.to_string())
print(r[r.method=='Final, arrival order'][['month','tp','fp','fn','stopped']].to_string(index=False))
z = pd.concat(miss); fr = z[z.is_fraud==1]
for lab, d in [('caught', fr[fr.flag]), ('missed', fr[~fr.flag]), ('wrong flags', z[z.flag & (z.is_fraud==0)])]:
    for per, dd in d.groupby(d.t.dt.month >= 5):
        print(lab, 'MayJun' if per else 'JanApr', len(dd), 'new partner', int(dd.new.sum()), 'under 2000', int((dd.claim_amount_inr<2000).sum()), 'not inspected', int((dd.partner_inspected=='N').sum()), 'rs', round(dd.claim_amount_inr.sum()))
