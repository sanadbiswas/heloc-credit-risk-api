# HELOC Credit-Risk API

[![CI](https://github.com/sanadbiswas/heloc-credit-risk-api/actions/workflows/ci.yml/badge.svg)](https://github.com/sanadbiswas/heloc-credit-risk-api/actions/workflows/ci.yml)

A service that scores one applicant for a home equity line of credit. It returns
the risk of default, a decision, and the main reasons for the risk.

**Try it:** https://heloc-credit-risk-api.onrender.com/docs
(The free server sleeps. The first request can take about a minute.)

## Example

Send the 23 credit-bureau values of one person to `POST /predict`. The answer:

```json
{
  "decision": "decline",
  "risk": 0.6814,
  "cutoff": 0.5411,
  "reasons": [
    "Credit-bureau risk score",
    "Card balances compared with credit limits",
    "Share of accounts never paid late"
  ]
}
```

## Results

Measured once, on 1,975 applicants that were not used for any choice.

| Rule | ROC AUC | Default rate among approved (about 50% approved) |
|---|---|---|
| Bureau score alone | | 31.0% |
| **This model** (tuned XGBoost) | 0.809 (95% interval 0.789 to 0.827) | **28.0%** |
| Logistic regression | 0.809 | |

- Compared with the bureau score alone, the default rate among approved applicants
  is 2.95 percentage points lower (95% interval 1.15 to 4.72).
- XGBoost ties logistic regression on this data.
- The probabilities are well calibrated (Brier score 0.178).

## How it works

1. **Clean:** a data dictionary turns special codes and impossible values into
   missing values, and flag columns keep the meaning of each code.
2. **Select:** a target permutation test keeps 13 of 35 columns.
3. **Score:** XGBoost, tuned with Optuna and tracked with MLflow.
4. **Decide:** approve when the risk is at or below 0.5411. This cutoff approves
   about half of the applicants.
5. **Explain:** SHAP values give up to four reasons.

Data: FICO HELOC, OpenML dataset 45553 (9,871 applicants).

## Run it

With Docker:

```bash
docker build -t heloc-api .
docker run --rm -p 8000:8000 heloc-api
```

Then open http://localhost:8000/docs.

For development (Python 3.12 or newer):

```bash
pip install -r requirements-dev.txt
pip install -e .
python -m pytest
```

To repeat the training:

```bash
python -m heloc_risk.train      # compare the models
python -m heloc_risk.tune       # search for settings (about 5 minutes)
python -m heloc_risk.policy     # check calibration, choose the cutoff
python -m heloc_risk.finalize   # final test, save the model
```

## Limits

- This is a demonstration, not a lending product.
- 52% of the people in this data are Bad. In a real portfolio the share is much
  lower, so the risks and the cutoff cannot be used there directly.
- The test rows were chosen at random. There is no test on data from a later period.
- The data has no protected attributes, so fairness between groups was not tested.
- The reasons explain the model. They are not a legal adverse action notice.