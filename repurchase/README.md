# Predicting repeat purchases in the next 30 days

**Which customers would you put on a review list if the team could cover 20% of active buyers?** I compared two simple rules with logistic regression and gradient boosting on a UK retailer’s transaction history.

On the final 30 days, **sorting by invoice count found 396 returning buyers in 511 places**. Gradient boosting found 375, despite earning the highest average precision across the full ranking. For this queue size, I would start with invoice count and check the result against another season before deployment.

[Experiment code](forecast.py) · [Aggregate results](results.json) · [Offline tests](test_forecast.py)

## What happened on the held-out month

Of 2,559 customers active in the previous 90 days, 1,101 bought again between **9 November and 8 December 2011**. That gives a 43.0% return rate across the cohort. A hit means that a customer on the list made at least one qualifying purchase during those 30 days.

| Ranking rule | ROC AUC | Average precision | Hits in 511 places | Precision at 20% |
| --- | ---: | ---: | ---: | ---: |
| Most recent purchase first | 0.590 | 0.505 | 282 | 55.2% |
| Most invoices first | 0.691 | 0.623 | **396** | **77.5%** |
| Gradient boosting | **0.705** | **0.674** | 375 | 73.4% |

At the 20% budget, boosting found 93 more buyers than recency and 21 fewer than invoice count. The estimated precision differences were **+18.2 percentage points** versus recency (95% interval +13.3 to +23.7) and **−4.1 points** versus invoice count (−6.5 to −0.6).

- **Uncertainty.** Each of 2,000 paired bootstrap draws resamples customers with replacement, reconstructs both lists and records their precision difference. The percentile intervals describe variation within this cohort, conditional on the fitted model. They cannot capture shifts in season or retailer.
- **Ties.** Rankings keep input order for equal scores. The original snapshots are sorted by customer key, and bootstrap draws use draw order. For invoice count, 509 customers had more than two invoices. Choosing any two of the 565 buyers with exactly two invoices gives 395 to 397 hits. The choice cannot reverse the result.
- **Other budgets.** The [saved curve](results.json) contains counts for 5% through 50% in steps of five points. At 10%, boosting found 212 buyers against 211 for invoice count. Those comparisons are exploratory. The original selection criterion stays at 20%, rounded down to a whole number of customers.

## How I kept the forecast chronological

At each cutoff, a customer qualifies with a purchase in the preceding 90 days. History includes the start of that window and stops just before midnight at the cutoff. The label includes purchases from that midnight until just before midnight 30 days later. The next snapshot starts when the previous label period ends.

| Stage | Cutoffs in 2011 | Customer snapshots | Use |
| --- | --- | ---: | --- |
| Train | 14 March to 10 September, every 30 days | 13,189 | Fit both candidate models |
| Validate | 10 October | 2,210 | Choose by hits in 442 places |
| Refit | All eight earlier cutoffs | 15,399 | Fit the selected model on all available labels |
| Test | 9 November | 2,559 | Compare against the two rules |

The same buyer can appear at successive cutoffs. The task forecasts future behavior among active customers. Customer IDs only group transactions and match labels. The models receive eight features computed from past sales only.

- **Recency, frequency and monetary value** measure days since the last purchase, distinct invoices and gross spend.
- **Basket and activity features** measure distinct product codes, units purchased, average invoice value, days between first and last purchase, and invoices in the last 30 days.

The logistic model uses log-transformed, standardized features. The histogram gradient booster uses 100 iterations and up to 15 leaves per tree. Both configurations are fixed in [forecast.py](forecast.py). Boosting won validation by one hit, **304 against 303** for logistic regression. Invoice count scored 302 and recency 176. Only the winning learned model advanced to the final comparison with the two rules.

## Data and limits

Daqing Chen (2015). [Online Retail](https://doi.org/10.24432/C5BW33). [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The workbook contains 541,909 invoice lines from 1 December 2010 through 9 December 2011. The last day ends at 12:50, so the experiment excludes that date. I kept identified customers, six-digit sales invoices, product codes with five digits and optional letters, positive quantities and positive prices. Removing exact duplicate rows left **390,545 lines on 18,361 invoices**.

These rules approximate merchandise purchases. They can discard legitimate repeat lines or unusual stock codes. Gross spend excludes cancellations and does not offset returns. The test period covers holiday shopping at a single retailer. The results measure purchasing propensity. Measuring whether outreach causes extra sales would require a controlled experiment.

## Reproduce the run

From the repository root on Python 3.12, run the following in a POSIX shell. The tests use small local fixtures. The forecast command downloads the [official archive](https://archive.ics.uci.edu/static/public/352/online+retail.zip), verifies the workbook and produces aggregate JSON.

```sh
cd repurchase
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s . -p 'test_*.py' -v
python forecast.py --output reproduced.json
diff -u results.json reproduced.json
```

For an offline run with the original workbook, replace the forecast command with the following.

```sh
python forecast.py --xlsx "../Online Retail.xlsx" --output reproduced.json
```

The workbook SHA-256 is `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`. Training uses a fixed seed of 42 and single-thread limits. The repository stores aggregate counts and metrics only.
