"""Train the final model, score it once on the test set and save it."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from heloc_risk.config import (
    MODEL_PATH,
    N_BOOTSTRAP,
    POLICY_PATH,
    RANDOM_STATE,
    TEST_METRICS_PATH,
)
from heloc_risk.data import load_data, split_data
from heloc_risk.model import build_tuned_model
from heloc_risk.train import build_logistic

logger = logging.getLogger(__name__)


def bootstrap_interval(
    metric: Callable[[np.ndarray], float], n_rows: int
) -> tuple[float, float]:
    """Return a 95% interval by recomputing the metric on resampled rows."""
    rng = np.random.default_rng(RANDOM_STATE)
    values = [metric(rng.integers(0, n_rows, n_rows)) for _ in range(N_BOOTSTRAP)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    """Run the final test and save the model and the metrics."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cutoff = json.loads(Path(POLICY_PATH).read_text())["cutoff"]

    model = build_tuned_model().fit(X_train, y_train)
    logistic = build_logistic().fit(X_train, y_train)

    bad = y_test.to_numpy()
    risk = model.predict_proba(X_test)[:, 1]
    logistic_risk = logistic.predict_proba(X_test)[:, 1]

    # The bureau-score rule approves the same number of people as our model.
    approved = risk <= cutoff
    bureau_order = np.argsort(-X_test["ExternalRiskEstimate"].to_numpy(), kind="stable")
    bureau_approved = np.zeros(len(bad), dtype=bool)
    bureau_approved[bureau_order[: approved.sum()]] = True

    def auc(rows: np.ndarray) -> float:
        return roc_auc_score(bad[rows], risk[rows])

    def default_gap(rows: np.ndarray) -> float:
        b = bad[rows]
        return b[bureau_approved[rows]].mean() - b[approved[rows]].mean()

    all_rows = np.arange(len(bad))
    metrics = {
        "auc": auc(all_rows),
        "auc_95_interval": bootstrap_interval(auc, len(bad)),
        "auc_logistic": roc_auc_score(bad, logistic_risk),
        "brier": brier_score_loss(bad, risk),
        "approval_rate": approved.mean(),
        "default_rate_everyone": bad.mean(),
        "default_rate_model": bad[approved].mean(),
        "default_rate_bureau_score": bad[bureau_approved].mean(),
        "default_gap": default_gap(all_rows),
        "default_gap_95_interval": bootstrap_interval(default_gap, len(bad)),
    }
    metrics = {name: np.round(value, 4).tolist() for name, value in metrics.items()}

    Path(TEST_METRICS_PATH).write_text(json.dumps(metrics, indent=2) + "\n")
    Path(MODEL_PATH).parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    logger.info(json.dumps(metrics, indent=2))
    logger.info("Model saved to %s", MODEL_PATH)


if __name__ == "__main__":
    main()
