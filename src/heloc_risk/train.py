"""Compare models with cross-validation on the training data."""

import logging

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from heloc_risk.config import N_SPLITS, RANDOM_STATE
from heloc_risk.data import load_data, split_data
from heloc_risk.preprocess import DataDictionaryCleaner

logger = logging.getLogger(__name__)


def build_logistic() -> Pipeline:
    """Build the baseline: cleaner, median imputer, scaler, logistic regression."""
    return Pipeline(
        [
            ("cleaner", DataDictionaryCleaner()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )


def build_xgboost() -> Pipeline:
    """Build the XGBoost pipeline: cleaner, then XGBoost."""
    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        enable_categorical=True,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("cleaner", DataDictionaryCleaner()), ("classifier", classifier)])


def main() -> None:
    """Load the data, then score each model with the same folds."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)

    models = {"Logistic regression": build_logistic(), "XGBoost": build_xgboost()}
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        logger.info("%s: %.4f (std %.4f)", name, scores.mean(), scores.std())


if __name__ == "__main__":
    main()
