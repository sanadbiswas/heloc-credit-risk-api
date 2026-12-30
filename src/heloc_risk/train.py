"""Compare models with cross-validation on the training data."""

import logging

import mlflow
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from heloc_risk.config import (
    DEFAULT_XGB_PARAMS,
    EXPERIMENT_NAME,
    N_SPLITS,
    RANDOM_STATE,
    TRACKING_URI,
)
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


def build_xgboost(
    params: dict[str, float] | None = None,
    select_features: bool = False,
    cache_dir: str | None = None,
) -> Pipeline:
    """Build the XGBoost pipeline: cleaner, optional feature selection, XGBoost.

    Args:
        params: XGBoost settings. The defaults in config.py are used when None.
        select_features: Add the permutation-test selector.
        cache_dir: Folder for saved results of the steps before XGBoost.
    """
    steps = [("cleaner", DataDictionaryCleaner())]
    if select_features:
        steps.append(("selector", SignificantFeatureSelector()))
    classifier = XGBClassifier(
        **(params or DEFAULT_XGB_PARAMS),
        enable_categorical=True,
        random_state=RANDOM_STATE,
    )
    steps.append(("classifier", classifier))
    return Pipeline(steps, memory=cache_dir)


def get_logged_params(model: Pipeline) -> dict[str, object]:
    """Return the settings worth recording: the steps and the classifier's parameters."""
    classifier_params = model.named_steps["classifier"].get_params()
    params = {k: v for k, v in classifier_params.items() if v is not None}
    params["steps"] = " > ".join(model.named_steps)
    if "selector" in model.named_steps:
        selector = model.named_steps["selector"]
        params["selector_alpha"] = selector.alpha
        params["selector_n_permutations"] = selector.n_permutations
    return params


def count_features(fitted_models: list[Pipeline]) -> str:
    """Return how many features the classifier received, as a range if folds differ."""
    counts = [m.named_steps["classifier"].n_features_in_ for m in fitted_models]
    low, high = min(counts), max(counts)
    return str(low) if low == high else f"{low}-{high}"


def main() -> None:
    """Load the data, then score each model with the same folds."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)

    models = {
        "Logistic regression": build_logistic(),
        "XGBoost": build_xgboost(),
        "XGBoost + permutation selection": build_xgboost(select_features=True),
    }
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            results = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
                return_estimator=True,
                n_jobs=-1,
            )
            scores = results["test_score"]
            n_features = count_features(results["estimator"])
            mlflow.log_params(get_logged_params(model) | {"n_features": n_features})
            mlflow.log_metrics(
                {"cv_auc_mean": scores.mean(), "cv_auc_std": scores.std()}
            )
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
