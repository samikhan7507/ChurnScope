# Model card: ChurnScope churn classifier

*Generated from run `logistic_regression-20261211-193337` by `python -m churnscope.model_card`.*

## Intended use
Rank telecom customers by probability of leaving, so a retention team can decide whom to contact. It is a decision-support tool: a person reviews the list and chooses the action.

**Not intended for:** automated account actions, pricing or credit decisions, or use on customers whose profile differs a lot from the training data (a single US-style telecom sample).

## Data
Rows: train 4,225 · validation 1,409 · test 1,409 (stratified). Base churn rate in the test set: 26.5%.

## Method
- Feature engineering and preprocessing are part of one sklearn pipeline (no train/serve skew).
- Candidates are compared by 5-fold cross-validated ROC-AUC on the training split.
- The decision threshold is chosen on the **validation** split; the test split is used once.
- No class re-weighting, so probabilities stay interpretable (check the Brier score below).

| Model | CV ROC-AUC (train) | Validation ROC-AUC |
|---|---|---|
| logistic_regression (selected) | 0.8496 ± 0.012 | 0.8390 |
| hist_gradient_boosting | 0.8420 ± 0.010 | 0.8306 |

## Performance on the held-out test set
Decision threshold **0.221** (net_benefit, fitted on validation).

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.846 | 0.823–0.867 |
| PR-AUC | 0.654 | 0.601–0.704 |
| Precision | 49.1% | 45.2–52.9% |
| Recall | 83.2% | 79.1–86.8% |
| F1 | 0.617 | 0.581–0.651 |
| Brier score | 0.136 | |
| Customers flagged | 45.0% | |

Top 10% of customers by risk contain 28.6% of churners (2.9× lift); top 20% contain 50.0%.

## Business value (illustrative assumptions)
Success rate 25%, cost per contact $40, 12 months of the customer's own monthly charge kept when saved.

| Strategy | Net benefit on test set |
|---|---|
| Use the model (threshold above) | $44,534 |
| Contact everyone | $25,285 |
| Contact nobody | $0 |

These are assumptions, not measurements: with a very cheap offer, contacting everyone becomes competitive. The web app lets you vary all of them.

## Fairness slices (test set)
| Group | Value | n | Actual churn | Flagged | Precision | Recall |
|---|---|---|---|---|---|---|
| gender | Female | 687 | 28.1% | 45.7% | 50.3% | 81.9% |
| gender | Male | 722 | 25.1% | 44.3% | 47.8% | 84.5% |
| SeniorCitizen | 0 | 1187 | 23.3% | 39.8% | 46.1% | 79.0% |
| SeniorCitizen | 1 | 222 | 44.1% | 72.5% | 57.8% | 94.9% |

Differences in *flagged* rate partly reflect real differences in churn between groups. Review gaps before acting; gender and age are not used to decide who receives a retention offer.

## Limitations
- One public sample dataset; not validated on your customers or any other period.
- Static snapshot: no drift monitoring or scheduled retraining yet.
- Per-customer explanations are what-if estimates against a background sample: associative, not causal.
- Business figures depend entirely on the assumptions above.
