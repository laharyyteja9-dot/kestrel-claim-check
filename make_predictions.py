import pandas as pd
from features import load, build
from scoring import final_score
a = load(); X = build(a)
train = (a.is_test == 0) & a.is_fraud.notna(); test = a.is_test == 1
out = pd.DataFrame({'claim_id': a.claim_id[test], 'score': final_score(a, X, train, test).round(6)})
ids = pd.read_csv('data/test_unlabelled.csv', usecols=['claim_id'])
out = ids.merge(out, on='claim_id', how='left', validate='1:1')
assert len(out) == len(ids) and out.score.notna().all() and out.claim_id.is_unique
out.to_csv('predictions.csv', index=False)
