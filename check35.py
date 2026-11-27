import numpy as np, pandas as pd
from features import load, build
from scoring import final_score
a=load(); X=build(a); tot=0; net=0
for m in ['2026-05','2026-06']:
    s=pd.Timestamp(m+'-01'); tr=(a.t<s)&a.is_fraud.notna(); tg=(a.t>=s)&(a.t<s+pd.offsets.MonthBegin(1))&a.is_fraud.notna()
    y=a.is_fraud[tg].values; amt=a.claim_amount_inr[tg].values; o=np.argsort(-final_score(a,X,tr,tg),kind='stable'); h,r=o[:35],o[35:]
    v=y*amt-380*(1-y); c=y[h].sum()+5*y[r].mean(); n=v[h].sum()+5*v[r].mean(); tot+=c; net+=n; print(m,'35+5 expected caught',round(c,1),'net',round(n))
print('May-Jun total',round(tot,1),round(net))
d=a[(a.is_test==0)].copy(); d['new']=pd.to_datetime(d.onboarded_date)>='2025-10-01'
q=d[(d.t>='2026-05-01')&d.is_fraud.notna()]; g=q.groupby('partner_id').agg(f=('is_fraud','sum'),new=('new','first'))
print('new frauds',int(q[q.new].is_fraud.sum()),'of',int(q.is_fraud.sum()),'top7',int(g.f.nlargest(7).sum()),'new partners',int(g.new.sum()),'no fraud',int((g.new&(g.f==0)).sum()))
for lab,w in [('before',d.t<'2026-05-01'),('after',d.t>='2026-05-01')]:
    s=d[w]; sm=s[(s.claim_amount_inr<2000)&s.is_fraud.notna()]; print(lab,'small share',round((s.claim_amount_inr<2000).mean(),3),'small fraud rate',round(sm.is_fraud.mean(),4))
