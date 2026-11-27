# Kestrel warranty claim review

Ranks warranty claims so a person can choose which to review (at most 40 a month).
It does not decide that a claim is fraud. No paid API key and no model API is used.

## Run it
Use Python 3.13 (tested). The first `pip install` needs internet.

1. Copy `train.csv`, `test_unlabelled.csv`, `partners.csv`, `products.csv` into `data/`.
   They are not in this repository: Kestrel policy section 10 forbids publishing company data.
2. In this folder:

Windows (Command Prompt):

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

Mac or Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python app.py

3. Open http://127.0.0.1:8000 . Start-up trains several models (longer than before), so wait for it to finish.

Without the data files the app still starts and says what is missing.

## Endpoint
`POST /score` with one claim as JSON. Required fields: submitted_at (IST), partner_id, sku,
product_serial, days_since_purchase, claim_amount_inr, photo_attached (Y/N),
partner_inspected (Y/N), customer_prior_claims. claim_id is optional.
Returns score, priority, suggested_action, reasons, warnings.
Fault description and inspector note are ignored.

Reports: `MEMO.md` (for Ritu), `EVIDENCE.md` (results and failures).

## Rebuild the results
    python evidence.py           # figures in EVIDENCE.md
    python value_test.py         # money-based queue and calibration
    python zeros_test.py         # old-zero sensitivity
    python test_queue.py         # 40-place counter
    python check35.py            # random-pick check and partner figures
    python make_predictions.py   # predictions.csv
    python experiment.py         # logistic regression vs forest vs simple rules
    python stress.py             # stress tests, result delay
    python rule_check.py         # new-fraud rule
    python test_mix.py           # combinations that were tried
    python test_final.py         # backtest of the submitted formula
    python live_test.py          # claims taken in arrival order with a cut-off
    python test_app.py           # app matches predictions.csv; bad input

## How it works
* A random forest trained on past claims with a recorded outcome.
* A rule: partner joined under a year ago + claim under Rs 2,000 + no inspection,
  busier partners first.
* A claim ranks high if either ranks it high. The score is NOT a fraud probability.
* High priority: a money-based order (rough fraud chance x amount, less Rs 380 goodwill risk).
  It must be positive and reach the cut-off set from Jul-Sep 2026. The estimate is over-confident,
  so it is used only for ordering. predictions.csv is not affected.
* `POST /queue` with {"claim_id": "..."} (or the screen button) uses one of 40 places in the current
  calendar month. The same ID never uses two. Saved in data/review_queue.json. The person may add any
  claim, including a random pick. No login or remove button.

## Decisions I made where the brief was unclear
* Repeated claim IDs: keep the first submission (copies differ only in submission time).
* Blank outcomes are left out of training. Old Zoho zeros are used as given, although some
  may be undecided cases.
* A partner's past outcomes become usable 30 days after submission (assumption).
* Inspector note and fault text are not used. When the note is written is not documented.
* The form question about "Vireo, 650 tickets a week" looks like an error; this is Kestrel.

## Limits
See EXPECTED_PERFORMANCE.md. The rule and the way of combining were chosen after seeing
past results. Only 36 known frauds since the May rule change. In the arrival-order test,
May fell from 10 caught to 5. Results end 30 June 2026 and claim history 30 September 2026;
the app saves only queued claim IDs, not new claims, so history and the model need regular refreshing.
The server is for local demonstration: no login, not for production.
