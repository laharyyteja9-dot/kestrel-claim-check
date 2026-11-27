# Evidence: how well it works, and how often it does not

## How it was tested
Each month, January to June 2026, is scored by a model trained only on earlier months.
**These are not untouched data for the final method:** the new-fraud rule and the way of combining
were chosen after looking at these months. The July-September test claims have no outcomes.
Blank outcomes are excluded. A month's top 40 is chosen either with the whole month in view, or
in arrival order using a cut-off taken from the previous month (closer to live use).
Both assume earlier months' results are known when each month starts; partner history features
wait 30 days.

## May-June 2026 (1,422 claims with outcomes, 36 recorded frauds, 80 checks)
| Method | Found | Genuine flagged | Missed | Precision / P@40 | Recall | F1 | Accuracy | Wrong-flag rate | PR-AUC* |
|---|---|---|---|---|---|---|---|---|---|
| **Final, arrival order** | 21 | 59 | 15 | 26.2% | 58.3% | 0.362 | 94.8% | 4.3% | not applicable |
| Final, whole month | 26 | 54 | 10 | 32.5% | 72.2% | 0.448 | 95.5% | 3.9% | 0.533 |
| Random forest | 12 | 68 | 24 | 15.0% | 33.3% | 0.207 | 93.5% | 4.9% | 0.142 |
| New-fraud rule | 26 | 54 | 10 | 32.5% | 72.2% | 0.448 | 95.5% | 3.9% | 0.461 |
| All genuine | 0 | 0 | 36 | not defined | 0% | 0 | **97.5%** | 0% | not applicable |

## Money-based review queue (what the app now uses for High priority)
The score is turned into a rough fraud chance using only earlier months, then claims are ordered by
chance x amount - (1 - chance) x Rs 380. Only positive values qualify, so places can stay empty.
`predictions.csv` is unchanged and still ranks by fraud suspicion.
This was one extra method, added late after earlier results were known (`python value_test.py`).

| Replay, arrival order | Checks | Found | Genuine | Missed | Precision | Recall | F1 | Accuracy | Value found | Net | Net if Rs 260 per check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| May-Jun, money queue | 80 | 23 | 57 | 13 | 28.8% | 63.9% | 0.397 | 95.1% | Rs 33,583 | Rs 11,923 | -Rs 8,877 |
| May-Jun, fraud-score order | 80 | 21 | 59 | 15 | 26.2% | 58.3% | 0.362 | 94.8% | Rs 28,955 | Rs 6,535 | -Rs 14,265 |
| Jan-Apr, money queue | 29 | 17 | 12 | 14 | 58.6% | 54.8% | 0.567 | 99.1% | Rs 139,521 | Rs 134,961 | Rs 127,421 |
| Jan-Apr, fraud-score order | 157 | 19 | 138 | 12 | 12.1% | 61.3% | 0.202 | 94.8% | Rs 138,556 | Rs 86,116 | Rs 45,296 |

Whole month, May-June: money queue found 27 (net Rs 20,873). May in arrival order: 7 of 14, net -Rs 836.
Jan-Apr accuracy for calling every claim genuine is 98.9%.

**The estimates are over-confident:** over Jan-Jun, claims given an estimate above 50% (average 68%)
were fraud 37% of the time (109 claims). Those given 30-50% (average 37%) were fraud 23% (30 claims).
The app therefore shows no chance or rupee estimate on screen.
(The API returns `queue_order_value` for ordering only.)
The sections below describe the fraud-score ranking.

## January-April 2026 (2,871 claims, 31 recorded frauds, 160 places)
| Method | Found | Genuine flagged | Missed | Precision | Recall | F1 | Accuracy | PR-AUC* |
|---|---|---|---|---|---|---|---|---|
| **Final, arrival order** (157 used) | 19 | 138 | 12 | 12.1% | 61.3% | 0.202 | 94.8% | not applicable |
| Final, whole month | 20 | 140 | 11 | 12.5% | 64.5% | 0.209 | 94.7% | 0.538 |
| Random forest | 20 | 140 | 11 | 12.5% | 64.5% | 0.209 | 94.7% | **0.642** |
| New-fraud rule | 0 | 160 | 31 | 0% | 0% | 0 | 93.3% | 0.012 |
| All genuine | 0 | 0 | 31 | not defined | 0% | 0 | 98.9% | not applicable |

*PR-AUC is average precision, calculated per month and then averaged. It describes the ranking,
not the arrival-order cut-off. With so few frauds, perfect use of 40 places still gives low
precision: at most 45% in May-June and 19% in January-April.

## Rupees (fraud value found minus Rs 380 per genuine claim flagged)
| Final method | May-Jun net | Jan-Apr net |
|---|---|---|
| Arrival order | Rs 6,535 | Rs 86,116 |
| Whole month | Rs 17,305 | Rs 98,453 |

Arrival order by month (found / missed): Jan 5/3, Feb 5/0, Mar 6/3, Apr 3/6, **May 5/9**, Jun 16/6.
Staff and other review costs are not included.

## Where it fails (whole-month version)
* May-June: 10 frauds missed (Rs 29,298). 8 involved partners under a year old, and 9 were
  under Rs 2,000 and not inspected.
* May-June: of 54 wrong flags, 52 were from partners under a year old. **This is a fairness risk.**
* January-April: 11 frauds missed (Rs 39,069), all from partners over a year old.
* A new kind of fraud: the forest alone found 0 of 14 in May. The rule helped in this replay
  only because it was written knowing the pattern.
* Slow results (forest alone, retrained weekly, May-June): 17 of 36 found with a 7-day delay,
  8 with 14 days, 2 with 30 days.
* Without partner features the forest fell from 8 to 3 of 22 in June (ranking by rupees).
  It depends heavily on partner history.

## What was tried and dropped
* Logistic regression: 4 of 22 in June against 12 for the forest (ranking by score).
* A plain average of forest and rule: 3 of 31 in January-April.
* Sharing the 40 places equally: 19 of 31 and 21 of 36, but it gave no single score per claim.
* Final choice, "high if either ranks it high": 20 of 31 and 26 of 36. It was the third
  combination tried, so its figures are likely optimistic.
* 35 picks plus 5 random: about 24.1 expected May-June catches against 26 (net about Rs 14,174
  against Rs 17,305, whole month). Its ability to reveal new patterns is untested.

## Not met
* **Proven "40 most valuable":** the money queue is an estimate. It cannot know which claims are truly
  most valuable, and in arrival order it cannot see later claims.
* The 40-place counter is for one local computer, counts by the calendar month in which a claim is
  added, and has no login or remove button.
* Nobody has checked whether the app's reasons make sense to Kestrel staff.
* Some old Zoho zeros may be undecided cases; they still cannot be identified. Sensitivity check
  (`python zeros_test.py`, fraud-score ranking, whole month): removing ALL Zoho rows from training
  changed catches from 20 to 20 (Jan-Apr) and 26 to 25 (May-Jun); average precision fell from
  0.538 to 0.388 and from 0.533 to 0.514. July-September monthly top 40s shared 39-40 claims.
  Old rows still feed partner history. This also removes true old frauds, so it does not isolate the zeros.
* A fresh test on unseen outcomes: not possible until new investigation results exist.

Reproduce with `python evidence.py` and `python check35.py`. Stress and delay figures:
`python stress.py`.
