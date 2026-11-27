"""Scores ONE claim. Uses the same features and formula as predictions.csv."""
import numpy as np, pandas as pd
from features import load, build
from scoring import fit, rule, pct, final_score
from value import calibrator, worth

REQUIRED = ['submitted_at','partner_id','sku','product_serial','days_since_purchase','claim_amount_inr',
            'photo_attached','partner_inspected','customer_prior_claims']

class BadClaim(ValueError): pass

class Engine:
    def __init__(self, data_dir='data'):
        self.a = load(data_dir); X = build(self.a)
        self.partners = pd.read_csv(f'{data_dir}/partners.csv').set_index('partner_id')
        self.products = pd.read_csv(f'{data_dir}/products.csv').set_index('sku')
        self.train = (self.a.is_test == 0) & self.a.is_fraud.notna()
        self.model = fit(X, self.a.is_fraud, self.train); self.model.n_jobs = 1
        self.Xtr = X[self.train]; self.typical = self.Xtr.median()
        self.ref_p = self.model.predict_proba(self.Xtr)[:,1]
        self.ref_rule = rule(self.a, X)[self.train]
        # cut-offs from the latest unlabelled months: top 40 of about 750 a month, and top 15%
        s = final_score(self.a, X, self.train, self.a.is_test == 1, self.model)
        self.cut_watch = float(np.quantile(s, .85))
        self.cal = calibrator(self.a, X)
        v = worth(self.cal, s, self.a.claim_amount_inr[self.a.is_test == 1].values)
        self.cut_value = float(np.quantile(v, 1 - 40/750))
        self.label_end = self.a.t[self.train].max()

    def check(self, c):
        if not isinstance(c, dict): raise BadClaim('Send one claim as a JSON object.')
        miss = [k for k in REQUIRED if c.get(k) in (None, '')]
        if miss: raise BadClaim('Missing: ' + ', '.join(miss))
        c = dict(c)
        for k in ['days_since_purchase','claim_amount_inr','customer_prior_claims']:
            try: c[k] = float(c[k])
            except (TypeError, ValueError): raise BadClaim(f'{k} must be a number.')
            if not np.isfinite(c[k]) or c[k] < 0: raise BadClaim(f'{k} must be zero or more.')
        if c['claim_amount_inr'] <= 0: raise BadClaim('claim_amount_inr must be above zero.')
        for k in ['photo_attached','partner_inspected']:
            c[k] = str(c[k]).strip().upper()
            if c[k] not in ('Y','N'): raise BadClaim(f'{k} must be Y or N.')
        try: c['t'] = pd.Timestamp(str(c['submitted_at']))
        except ValueError: raise BadClaim('submitted_at must look like 2026-10-01 14:30 (IST).')
        if pd.isna(c['t']) or c['t'].tzinfo: raise BadClaim('submitted_at must be IST without a time zone, like 2026-10-01 14:30.')
        if str(c['partner_id']) not in self.partners.index: raise BadClaim('Unknown partner_id. Add the partner to partners.csv, or review the claim by hand.')
        if str(c['sku']) not in self.products.index: raise BadClaim('Unknown sku. Check products.csv.')
        return c

    def features_for(self, c):
        row = {k: c[k] for k in REQUIRED}; row['t'] = c['t']
        cid = str(c.get('claim_id') or 'NEW-CLAIM'); row['claim_id'] = cid
        row.update(self.partners.loc[c['partner_id']]); row.update(self.products.loc[c['sku']])
        row['serial'] = ''.join(ch for ch in str(c['product_serial']).upper() if ch.isascii() and ch.isalnum())
        row['is_fraud'] = np.nan; row['is_test'] = 1
        a = self.a
        before = (a.t < c['t']) | ((a.t == c['t']) & (a.claim_id < cid))
        h = a[before & (a.claim_id != cid) & ((a.partner_id == c['partner_id']) | (a.serial == row['serial']))]
        sub = pd.concat([h, pd.DataFrame([row])], ignore_index=True)
        return build(sub).iloc[[-1]], pd.DataFrame([row])

    def reasons(self, x, p):
        v = x.iloc[0]
        text = {
         'log_amount': 'The claim amount is a pattern the model links with past fraud.',
         'amount_to_price': f'The claim is {v.amount_to_price:.0%} of the product list price.',
         'days_since_purchase': f'Days since purchase: {v.days_since_purchase:.0f}.',
         'customer_prior_claims': f'Customer has {v.customer_prior_claims:.0f} earlier claim(s).',
         'serial_seen_before': 'This serial number appears on an earlier claim.',
         'no_photo': 'No photo is attached.', 'not_inspected': 'The claim was not inspected.',
         'under_2000': 'The claim is under Rs 2,000.', 'just_under_2000': 'The claim is just under Rs 2,000.',
         'after_may_small': 'It is a small claim made after the May 2026 rule change.',
         'partner_age_days': f'Days since this partner joined: {v.partner_age_days:.0f}.',
         'partner_claims_30d': f'This partner sent {v.partner_claims_30d:.0f} other claim(s) in the last 30 days.',
         'partner_small_share_30d': f"{v.partner_small_share_30d:.0%} of this partner's claims in the last 30 days were under Rs 2,000.",
         'partner_known_frauds': f'Confirmed frauds on record for this partner: {v.partner_known_frauds:.0f}.',
         'partner_known_fraud_rate': "This partner's record of confirmed fraud raises the score."}
        # a yes/no sign is only a reason when it is actually present
        flags = ['serial_seen_before','no_photo','not_inspected','under_2000','just_under_2000','after_may_small']
        cols = [k for k in text if not (k in flags and v[k] == 0)
                and not (k in ('partner_known_frauds','partner_known_fraud_rate') and v.partner_known_frauds == 0)]
        alt = pd.concat([x]*len(cols), ignore_index=True)
        for i, k in enumerate(cols): alt.loc[i, k] = self.typical[k]
        drop = p - self.model.predict_proba(alt[x.columns])[:,1]
        return [text[cols[i]] for i in np.argsort(-drop)[:3] if drop[i] > 0.01]

    def score(self, claim):
        c = self.check(claim); x, row = self.features_for(c)
        p = float(self.model.predict_proba(x)[0,1]); fp = float(pct([p], self.ref_p)[0])
        r = float(rule(row.reset_index(drop=True), x.reset_index(drop=True)).iloc[0]); flagged = r >= 1000
        rp = float(pct([r], self.ref_rule)[0]) if flagged else 0.0
        s = round((max(fp, rp) + .001*fp) / 1.001, 6)
        v = float(worth(self.cal, s, c['claim_amount_inr'])[0])
        if v > 0 and v >= self.cut_value: level, action = 'High', "Add to this month's review queue if a place is free. A person decides."
        elif s >= self.cut_watch: level, action = 'Medium', 'Some warning signs, but not high in the money-based queue. Follow the normal process and note it.'
        else: level, action = 'Low', 'Follow the normal process. This does not prove the claim is genuine.'
        why = []
        if flagged: why.append(f'Recent fraud pattern: partner joined under a year ago, claim under Rs 2,000, no inspection. Other claims from this partner in 30 days: {x.partner_claims_30d.iloc[0]:.0f}.')
        # model reasons only when the model itself ranks this claim high
        if fp >= self.cut_watch:
            why += ['Past-data model: ' + t for t in self.reasons(x, p)]
        if not why: why = ['No strong warning sign found by either check.' if level == 'Low' else 'The combined ranking is raised, but no single clear reason stands out.']
        warn = ['The score ranks claims. It is not the chance of fraud. Priority also weighs the claim amount. Do not reject a claim because of it.']
        if x.partner_age_days.iloc[0] < 0: warn.append('Claim date is before the partner joining date. Check the record.')
        if c['t'] <= self.label_end: warn.append('This date is inside the training period, so this result is not a fair test.')
        elif c['t'] > self.a.t.max() + pd.Timedelta(days=7): warn.append("The app's claim history ends on 30 September 2026. Recent partner activity may be missing.")
        if c['t'] > self.label_end + pd.Timedelta(days=30): warn.append('Investigation results in this app end on 30 June 2026.')
        return {'claim_id': str(claim.get('claim_id') or ''), 'score': s, 'priority': level, 'month': c['t'].strftime('%Y-%m'),
                'queue_order_value': round(v, 2),
                'suggested_action': action, 'reasons': why, 'warnings': warn}
