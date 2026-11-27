import json, numpy as np, pandas as pd
from app import app, engine
from features import build
from scoring import final_score
c = app.test_client()
p = pd.read_csv('predictions.csv').set_index('claim_id').score
t = pd.read_csv('data/test_unlabelled.csv')
diff = []
for rec in t.sample(300, random_state=1).to_dict('records'):
    rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
    r = c.post('/score', json=rec); assert r.status_code == 200, r.json
    diff.append(abs(r.json['score'] - p[rec['claim_id']]))
print('app vs predictions.csv on 300 claims: max difference', max(diff))
base = {k: (None if pd.isna(v) else v) for k, v in t.iloc[0].to_dict().items()}
for name, bad in {'empty':{}, 'list':[1], 'text amount':{**base,'claim_amount_inr':'abc'}, 'negative':{**base,'claim_amount_inr':-1},
  'bad date':{**base,'submitted_at':'x'}, 'timezone':{**base,'submitted_at':'2026-10-01T10:00:00Z'}, 'bad partner':{**base,'partner_id':'ZZ'},
  'bad sku':{**base,'sku':'ZZ'}, 'bad Y/N':{**base,'photo_attached':'maybe'}, 'infinite':{**base,'claim_amount_inr':'inf'}}.items():
    r = c.post('/score', json=bad); print(name, r.status_code, r.json.get('error')); assert r.status_code == 400
print('not JSON', c.post('/score', data='hello').status_code)
lv = []
for rec in t.sample(300, random_state=2).to_dict('records'):
    lv.append(c.post('/score', json={k:(None if pd.isna(v) else v) for k,v in rec.items()}).json['priority'])
print(pd.Series(lv).value_counts().to_dict())
