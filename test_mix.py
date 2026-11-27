import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from features import load, build
from scoring import scores
a=load(); X=build(a); rows=[]; keep={}
for m in ['2026-01','2026-02','2026-03','2026-04','2026-05','2026-06']:
    s=pd.Timestamp(m+'-01'); tg=(a.t>=s)&(a.t<s+pd.offsets.MonthBegin(1))&a.is_fraud.notna(); tr=(a.t<s)&a.is_fraud.notna()
    S=scores(a,X,tr,tg); yy=a.is_fraud[tg].values; amt=a.claim_amount_inr[tg].values
    lists={k:np.argsort(-v,kind='stable') for k,v in S.items()}
    # half the slots each (no double counting)
    pick=[]; i=j=0; F,R=lists['forest'],lists['rule']
    while len(pick)<40:
        L = F if len(pick)%2==0 else R
        pick.append(next(x for x in L if x not in pick))
    lists['half_half']=np.array(pick)
    for k,o in lists.items():
        top=o[:40]; c=yy[top].sum()
        row=dict(month=m,method=k,caught=int(c),frauds=int(yy.sum()),net=(yy[top]*amt[top]).sum()-380*(40-c),acc=1-((40-c)+(yy.sum()-c))/len(yy))
        if k in S: row.update(ap=ap(yy,S[k]),auc=auc(yy,S[k]))
        rows.append(row)
    # 35 priority + 5 random from the rest (average of 2000 draws)
    for base in ['mix','half_half']:
        o=lists[base]; head=o[:35]; rest=np.setdiff1d(np.arange(len(yy)),head); g=np.random.RandomState(0)
        d=[g.choice(rest,5,replace=False) for _ in range(2000)]
        rows.append(dict(month=m,method=base+'_35+5random',caught=yy[head].sum()+np.mean([yy[x].sum() for x in d]),frauds=int(yy.sum()),
          net=sum(yy[head]*amt[head])-380*(35-yy[head].sum())+np.mean([(yy[x]*amt[x]-380*(1-yy[x])).sum() for x in d])))
    if m=='2026-06': keep=(S,yy)
r=pd.DataFrame(rows); r.to_csv('results_mix.csv',index=False)
print(r.pivot(index='method',columns='month',values='caught').round(1).to_string())
r['p']=np.where(r.month>='2026-05','MayJun','JanApr')
print(r.groupby(['p','method']).agg(caught=('caught','sum'),frauds=('frauds','sum'),net=('net','sum'),ap=('ap','mean'),auc=('auc','mean'),acc=('acc','mean')).round(3).to_string())
print(r[(r.month=='2026-06')].round(3).to_string(index=False))
S,yy=keep; g=np.random.RandomState(1); boot={k:[] for k in S}
for _ in range(2000):
    i=g.randint(0,len(yy),len(yy))
    if yy[i].sum()==0: continue
    for k in S: boot[k].append((auc(yy[i],S[k][i]),ap(yy[i],S[k][i])))
for k,v in boot.items(): print(k,'June 90% range auc,ap',np.percentile(v,[5,95],axis=0).round(2).tolist())
