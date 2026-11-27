import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
exec(open('experiment.py').read().split("res = []")[0])
june = (a.t>='2026-06-01')&(a.t<'2026-07-01')&y.notna(); tr = (a.t<'2026-06-01')&y.notna()
def top40(s, mask, yy):
    s = np.asarray(s); amt=a.claim_amount_inr[mask].values; v=s*amt-(1-s)*380; i=np.argsort(-v)[:40]; return int(yy[mask].values[i].sum())
def run(cols, seeds=range(5), train=tr, kind='forest'):
    out=[]
    for s in seeds:
        m = models[kind]()
        if kind=='forest': m.set_params(random_state=s)
        p = m.fit(X[cols][train], y[train]).predict_proba(X[cols][june])[:,1]; out.append((top40(p,june,y), ap(y[june],p)))
    return [o[0] for o in out], np.round([o[1] for o in out],3)
partner=[c for c in X if c.startswith('partner_')]
print('all', run(list(X)))
print('no partner features', run([c for c in X if c not in partner]))
print('no partner label history', run([c for c in X if 'known' not in c]))
print('train post-May only', run(list(X), train=tr&(a.t>='2026-05-01')))
print('train crm only', run(list(X), train=tr&(a.source=='crm')))
# hindsight rule, designed after looking at June: NOT a fair test
r = ((X.partner_age_days<365)&(a.claim_amount_inr<2000)&(a.partner_inspected=='N'))*1000 + X.partner_claims_30d
for m in ['05','06']:
    mk=(a.t.dt.strftime('%Y-%m')=='2026-'+m)&y.notna(); i=r[mk].sort_values(ascending=False).index[:40]; print('hindsight rule',m,int(y[i].sum()),'of',int(y[mk].sum()))
# weekly walk-forward, by label delay
from features import LABEL_LAG
import features
for delay in (7,14,30):
    features.LABEL_LAG=pd.Timedelta(days=delay); Xd=build(a); P=pd.Series(np.nan,index=a.index)
    for w in pd.date_range('2026-05-01','2026-06-30',freq='7D'):
        te=(a.t>=w)&(a.t<w+pd.Timedelta(days=7))&y.notna(); trn=(a.t<w-pd.Timedelta(days=delay))&y.notna()
        for k in models: 
            m=models[k]().fit(Xd[trn],y[trn]); P.loc[te]=m.predict_proba(Xd[te])[:,1]
            if k=='forest': pass
            a.loc[te,'p_'+k]=P[te]
    for k in models:
        mk=a.t.between('2026-05-01','2026-06-30 23:59')&y.notna()
        c=[];net=0
        for mm in (5,6):
            s=a[mk&(a.t.dt.month==mm)]; v=s['p_'+k]*s.claim_amount_inr-(1-s['p_'+k])*380; top=s.loc[v.sort_values(ascending=False).index[:40]]
            c.append(int(top.is_fraud.sum())); net+=(top.is_fraud*top.claim_amount_inr-380*(1-top.is_fraud)).sum()
        print('weekly retrain, delay',delay,k,'caught May/Jun',c,'net',round(net),'AP',round(ap(y[mk],a['p_'+k][mk]),3),'meanp',round(a['p_'+k][mk].mean(),4),'true',round(y[mk].mean(),4))
