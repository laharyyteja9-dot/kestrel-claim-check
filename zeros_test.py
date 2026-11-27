"""Old-zero sensitivity: remove every legacy Zoho row from TRAINING (history features unchanged)."""
import numpy as np
from sklearn.metrics import average_precision_score as ap
from features import load, build
from scoring import final_score
import pandas as pd
a=load(); X=build(a)
for name,keep in [('all rows',a.t.notna()),('no Zoho rows in training',a.source!='legacy_zoho')]:
    for per,ms in [('Jan-Apr',['2026-01','2026-02','2026-03','2026-04']),('May-Jun',['2026-05','2026-06'])]:
        c=n=0; aps=[]
        for m in ms:
            s=pd.Timestamp(m+'-01'); tr=(a.t<s)&a.is_fraud.notna()&keep; tg=(a.t>=s)&(a.t<s+pd.offsets.MonthBegin(1))&a.is_fraud.notna()
            p=final_score(a,X,tr,tg); y=a.is_fraud[tg].values; c+=y[np.argsort(-p,kind='stable')[:40]].sum(); n+=y.sum(); aps.append(ap(y,p))
        print(name,per,int(c),'of',int(n),'AP',round(np.mean(aps),3))
tr=(a.is_test==0)&a.is_fraud.notna(); te=a.is_test==1
p1=pd.Series(final_score(a,X,tr,te)); p2=pd.Series(final_score(a,X,tr&(a.source!='legacy_zoho'),te))
m=a.t[te].dt.month.values
print('rank correlation',round(p1.corr(p2,method='spearman'),3),'top40 overlap by month',[len(set(p1[m==k].nlargest(40).index)&set(p2[m==k].nlargest(40).index)) for k in (7,8,9)])
