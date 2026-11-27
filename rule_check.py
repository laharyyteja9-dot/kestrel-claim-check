import numpy as np
from features import load, build
a=load(); X=build(a)
flag=(X.partner_age_days<365)&(a.claim_amount_inr<2000)&(a.partner_inspected=='N')
r=flag*1000+X.partner_claims_30d
for m in ['2026-04','2026-05','2026-06','2026-07','2026-08','2026-09']:
    mk=(a.t.dt.strftime('%Y-%m')==m); s=a[mk&((a.is_fraud.notna())|(a.is_test==1))]
    top=s.loc[r[s.index].sort_values(ascending=False,kind='stable').index[:40]]
    line=f'{m} claims={len(s)} matching_rule={int(flag[s.index].sum())}'
    if m<'2026-07':
        c=int(top.is_fraud.sum()); st=(top.is_fraud*top.claim_amount_inr).sum(); n=int(s.is_fraud.sum())
        line+=f' caught={c}/{n} wrong={40-c} stopped={st:.0f} net={st-380*(40-c):.0f} acc={1-((40-c)+(n-c))/len(s):.3f} all_genuine={1-n/len(s):.3f} fraud_rs={(s.is_fraud*s.claim_amount_inr).sum():.0f}'
        # tie sensitivity
        cs=[int(s.loc[(r[s.index]+np.random.RandomState(k).rand(len(s))*.5).sort_values(ascending=False).index[:40]].is_fraud.sum()) for k in range(200)]
        line+=f' tie_range={min(cs)}-{max(cs)}'
    print(line)
