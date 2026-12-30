"""The chosen model: tuned XGBoost on the selected features."""

import json
from pathlib import Path

from sklearn.pipeline import Pipeline

from heloc_risk.config import BEST_PARAMS_PATH
from heloc_risk.train import build_xgboost


def build_tuned_model(cache_dir: str | None = None) -> Pipeline:
    """Build the pipeline with the best settings found by Optuna."""
    params = json.loads(Path(BEST_PARAMS_PATH).read_text())
    return build_xgboost(params, select_features=True, cache_dir=cache_dir)
