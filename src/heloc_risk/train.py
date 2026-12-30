"""Compare models with cross-validation on the training data."""

import logging

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from heloc_risk.config import N_SPLITS, RANDOM_STATE
from heloc_risk.data import load_data, split_data
from heloc_risk.feature_selection import SignificantFeatureSelector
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


def build_xgboost(select_features: bool = False) -> Pipeline:
    """Build the XGBoost pipeline: cleaner, optional feature selection, XGBoost."""
    steps = [("cleaner", DataDictionaryCleaner())]
    if select_features:
        steps.append(("selector", SignificantFeatureSelector()))
    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        enable_categorical=True,
        random_state=RANDOM_STATE,
    )
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def count_features(model: Pipeline) -> int:
    """Return how many columns reach the classifier of a fitted pipeline."""
    return model.named_steps["classifier"].n_features_in_


def main() -> None:
    """Load the data, then score each model with the same folds."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)

    models = {
        "Logistic regression": build_logistic(),
        "XGBoost": build_xgboost(),
        "XGBoost + permutation selection": build_xgboost(select_features=True),
    }
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for name, model in models.items():
        results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            return_estimator=True,
        )
        scores = results["test_score"]
        counts = [count_features(fitted) for fitted in results["estimator"]]
        if min(counts) == max(counts):
            n_features = str(counts[0])
        else:
            n_features = f"{min(counts)}-{max(counts)}"
        logger.info(
            "%s (%s features): mean %d-fold CV AUC %.4f (std %.4f)",
            name,
            n_features,
            N_SPLITS,
            scores.mean(),
            scores.std(),
        )


if __name__ == "__main__":
    main()