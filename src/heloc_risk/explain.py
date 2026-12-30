"""Explain a risk: which features raised it most."""

import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import DMatrix

from heloc_risk.config import MAX_REASONS

# The wording is neutral on purpose. A feature can raise the risk by being too high,
# too low or missing, so the text only names the feature.
REASON_TEXTS = {
    "ExternalRiskEstimate": "Credit-bureau risk score",
    "AverageMInFile": "Average age of credit accounts",
    "NumSatisfactoryTrades": "Number of accounts in good standing",
    "PercentTradesNeverDelq": "Share of accounts never paid late",
    "MSinceMostRecentDelq": "Time since the last late payment",
    "PercentInstallTrades": "Share of installment loans among accounts",
    "MSinceMostRecentInqexcl7days": "Time since the last credit inquiry",
    "NumInqLast6M": "Number of credit inquiries in the last 6 months",
    "NetFractionRevolvingBurden": "Card balances compared with credit limits",
    "NumRevolvingTradesWBalance": "Number of cards and credit lines with a balance",
    "NumBank2NatlTradesWHighUtilization": "Number of cards close to their limit",
}


def feature_contributions(model: Pipeline, row: pd.DataFrame) -> pd.Series:
    """Return how much each feature moved the risk of one applicant.

    Values are SHAP values on the log-odds scale: above 0 raises the risk, below 0
    lowers it. A flag column such as X_is_7 is added to its feature X.
    """
    prepared = model[:-1].transform(row)
    names = list(model["selector"].get_feature_names_out())
    booster = model["classifier"].get_booster()
    data = DMatrix(prepared, feature_names=booster.feature_names)
    # The last value is the average, so it is dropped.
    values = booster.predict(data, pred_contribs=True)[0, :-1]
    features = [name.split("_is_")[0] for name in names]
    return pd.Series(values).groupby(features).sum()


def top_reasons(model: Pipeline, row: pd.DataFrame) -> list[str]:
    """Return the features that raised the risk most, strongest first."""
    contributions = feature_contributions(model, row).sort_values(ascending=False)
    raised = contributions[contributions > 0].head(MAX_REASONS)
    return [REASON_TEXTS[name] for name in raised.index]
