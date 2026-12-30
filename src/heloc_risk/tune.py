"""Tune XGBoost with Optuna and log every trial to MLflow."""

import json
import logging
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from heloc_risk.config import (
    BEST_PARAMS_PATH,
    CACHE_DIR,
    N_SPLITS,
    N_TRIALS,
    RANDOM_STATE,
    TRACKING_URI,
    TUNING_EXPERIMENT_NAME,
)
from heloc_risk.data import load_data, split_data
from heloc_risk.train import build_xgboost

logger = logging.getLogger(__name__)


def suggest_params(trial: optuna.Trial) -> dict[str, float]:
    """Define the search space."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1200, step=50),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
    }


def tune(X: pd.DataFrame, y: pd.Series, n_trials: int = N_TRIALS) -> optuna.Study:
    """Search for the settings with the best cross-validated ROC-AUC."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        model = build_xgboost(params, select_features=True, cache_dir=CACHE_DIR)
        with mlflow.start_run(run_name=f"trial_{trial.number}"):
            scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
            mlflow.log_params(params)
            mlflow.log_metrics(
                {"cv_auc_mean": scores.mean(), "cv_auc_std": scores.std()}
            )
        return scores.mean()

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return study


def main() -> None:
    """Run the search on the training data and save the best settings."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(TUNING_EXPERIMENT_NAME)

    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)
    study = tune(X_train, y_train)

    path = Path(BEST_PARAMS_PATH)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(study.best_params, indent=2) + "\n")
    logger.info("Best CV ROC-AUC: %.4f", study.best_value)
    logger.info("Best settings saved to %s: %s", path, study.best_params)


if __name__ == "__main__":
    main()
