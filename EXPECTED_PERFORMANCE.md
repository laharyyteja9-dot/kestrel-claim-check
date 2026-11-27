# Expected performance (written before any July-September outcomes were seen)

The grading measure was not stated. These ranges are a judgement, not a calculation.

| Measure | Best guess | Range |
|---|---|---|
| ROC AUC | 0.85 | 0.70 to 0.93 |
| Average precision | 0.30 | 0.10 to 0.55 |
| Share of fraud found in 40 checks a month | 45% | 20% to 65% |

## Backtest of the submitted formula (training on earlier months only)
- Jan-Apr 2026: 20 of 31 frauds in the monthly top 40
- May 2026: 10 of 14. June 2026: 16 of 22
- ROC AUC by month: 0.68 to 1.00. Average precision by month: 0.22 to 0.86

## Why I expect lower than the May-June backtest
1. The new-fraud rule was designed after looking at May and June. The way of combining it with
   the forest was picked after trying a plain average and shared slots on Jan-Jun.
2. Outcomes stop at 30 June, so partner history gets old during August and September.
3. Fraud has changed once already and may change again.
4. May-June has only 36 known frauds.
5. Some old zeros may really be undecided cases; they cannot be identified.

The monthly top-40 tests rank a whole month at once. Live decisions happen earlier.
The score is for ranking. It is NOT the probability of fraud.

## What I expect it to pick out, and why (added after the first version of this note; scores unchanged)
Mostly small, uninspected claims from partners under a year old, especially busy ones: this matched
most recorded May-June frauds. In July-September, 38 to 40 of each month's top 40 are from newer
partners. If the pattern has moved elsewhere, I expect it to miss it and to flag genuine claims.
