"""One value method, fixed before running: turn the score into a fraud chance using only EARLIER months'
out-of-time scores (isotonic), then rank by chance*amount - (1-chance)*380."""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from features import load, build
from scoring import fit, final_score
a=load(); X=build(a); months=pd.date_range('2025-07-01','2026-06-01',freq='MS'); oot={}
def month(s): return (a.t>=s)&(a.t<s+pd.offsets.MonthBegin(1))&a.is_fraud.notna()
for s in months:
    tr=(a.t<s)&a.is_fraud.notna(); m=fit(X,a.is_fraud,tr)
    prev=(a.t>=s-pd.offsets.MonthBegin(1))&(a.t<s)
    oot[s]=(final_score(a,X,tr,month(s),m), final_score(a,X,tr,prev,m), a.claim_amount_inr[prev].values)
rows=[]
for s in months[6:]:
    past=[k for k in months if k<s]
    iso=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(np.concatenate([oot[k][0] for k in past]), np.concatenate([a.is_fraud[month(k)] for k in past]))
    tg=month(s); y=a.is_fraud[tg].values; amt=a.claim_amount_inr[tg].values; sc,psc,pamt=oot[s]
    pr=iso.predict(sc); v=pr*amt-(1-pr)*380; pv=iso.predict(psc); vprev=pv*pamt-(1-pv)*380
    cut=np.quantile(vprev,1-40/750)
    live=np.where((v>=cut)&(v>0))[0][:40]; whole=np.argsort(-v,kind='stable')[:40]; whole=whole[v[whole]>0]
    for name,i in [('value, whole month',whole),('value, arrival order',live)]:
        c=int(y[i].sum()); st=(amt[i]*y[i]).sum()
        rows.append(dict(month=s.strftime('%Y-%m'),method=name,checks=len(i),found=c,frauds=int(y.sum()),stopped=round(st),net=round(st-380*(len(i)-c))))
r=pd.DataFrame(rows); print(r.to_string(index=False))
r['p']=np.where(r.month>='2026-05','May-Jun','Jan-Apr'); print(r.groupby(['p','method'])[['checks','found','frauds','stopped','net']].sum())

print('\nCalibration check, Jan-Jun (estimate from earlier months vs what happened)')
P=[];Y=[]
for s in months[6:]:
    past=[k for k in months if k<s]
    iso=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(np.concatenate([oot[k][0] for k in past]),np.concatenate([a.is_fraud[month(k)] for k in past]))
    P+=list(iso.predict(oot[s][0])); Y+=list(a.is_fraud[month(s)])
c=pd.DataFrame({'p':P,'y':Y}); c['band']=pd.cut(c.p,[-.001,.02,.1,.2,.3,.5,1])
print(c.groupby('band',observed=True).agg(claims=('y','size'),estimated=('p','mean'),actual=('y','mean')).round(3))
