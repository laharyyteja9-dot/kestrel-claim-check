"""Cleaning + features. Every history feature uses only EARLIER claims."""
import numpy as np, pandas as pd
LABEL_LAG = pd.Timedelta(days=30)   # assumption: an outcome is known 30 days after submission

def load(d='data'):
    tr = pd.read_csv(f'{d}/train.csv'); te = pd.read_csv(f'{d}/test_unlabelled.csv')
    tr = tr.sort_values('submitted_at').drop_duplicates('claim_id', keep='first')  # keep first submission
    a = pd.concat([tr.assign(is_test=0), te.assign(is_test=1, is_fraud=np.nan)], ignore_index=True)
    a['t'] = pd.to_datetime(a.submitted_at)
    a = a.merge(pd.read_csv(f'{d}/partners.csv'), on='partner_id', how='left')
    a = a.merge(pd.read_csv(f'{d}/products.csv'), on='sku', how='left')
    a['serial'] = a.product_serial.fillna('').str.upper().str.replace(r'[^A-Z0-9]', '', regex=True)
    return a.sort_values(['t', 'claim_id']).reset_index(drop=True)

def build(a):
    f = pd.DataFrame(index=a.index); amt = a.claim_amount_inr
    f['log_amount'] = np.log(amt); f['amount_to_price'] = amt / a.list_price_inr
    f['under_2000'] = (amt < 2000).astype(int)
    f['just_under_2000'] = ((amt >= 1850) & (amt < 2000)).astype(int)
    f['after_may_small'] = ((a.t >= '2026-05-01') & (amt < 2000)).astype(int)
    f['not_inspected'] = (a.partner_inspected == 'N').astype(int)
    f['no_photo'] = (a.photo_attached == 'N').astype(int)
    f['days_since_purchase'] = a.days_since_purchase
    f['customer_prior_claims'] = a.customer_prior_claims
    f['serial_seen_before'] = a.serial.duplicated().astype(int)
    f['partner_age_days'] = (a.t - pd.to_datetime(a.onboarded_date)).dt.days
    cols = ['partner_claims_30d', 'partner_small_share_30d', 'partner_known_frauds', 'partner_known_fraud_rate']
    h = np.zeros((len(a), 4))
    for _, g in a.groupby('partner_id'):
        t = g.t.values; small = (g.claim_amount_inr < 2000).values; y = g.is_fraud.values
        for j, i in enumerate(g.index):
            recent = (t < t[j]) & (t >= t[j] - np.timedelta64(30, 'D'))
            known = (t <= t[j] - LABEL_LAG.to_timedelta64()) & ~np.isnan(y)
            k = np.nansum(y[known])
            h[i] = [recent.sum(), small[recent].mean() if recent.any() else 0, k, (k + .1) / (known.sum() + 10)]
    f[cols] = h
    return f
