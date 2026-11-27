import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from features import load, build
from scoring import final_score
a=load(); X=build(a); rows=[]
for gap in (0,30):
  for m in ['2026-01','2026-02','2026-03','2026-04','2026-05','2026-06']:
    s=pd.Timestamp(m+'-01'); tg=(a.t>=s)&(a.t<s+pd.offsets.MonthBegin(1))&a.is_fraud.notna(); tr=(a.t<s-pd.Timedelta(days=gap))&a.is_fraud.notna()
    p=final_score(a,X,tr,tg); yy=a.is_fraud[tg].values; amt=a.claim_amount_inr[tg].values; top=np.argsort(-p,kind='stable')[:40]; c=yy[top].sum()
    rows.append(dict(gap=gap,month=m,caught=int(c),frauds=int(yy.sum()),wrong=int(40-c),stopped=(yy[top]*amt[top]).sum(),net=(yy[top]*amt[top]).sum()-380*(40-c),
      fraud_rs=(yy*amt).sum(),acc=1-(40-c+yy.sum()-c)/len(yy),ap=ap(yy,p),auc=auc(yy,p)))
r=pd.DataFrame(rows); r.to_csv('results_final.csv',index=False); print(r.round(3).to_string(index=False))
