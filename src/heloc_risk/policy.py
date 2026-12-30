"""Check the predicted probabilities and choose the approval cutoff."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from heloc_risk.config import (
    APPROVAL_RATE,
    CACHE_DIR,
    CALIBRATION_PLOT_PATH,
    N_BINS,
    N_SPLITS,
    POLICY_PATH,
    RANDOM_STATE,
)
from heloc_risk.data import load_data, split_data
from heloc_risk.model import build_tuned_model
from heloc_risk.train import build_logistic

logger = logging.getLogger(__name__)


def predict_out_of_fold(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Return a risk for every row, from a model that did not train on that row."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[
        :, 1
    ]


def calibration_table(risk: np.ndarray, y: pd.Series) -> pd.DataFrame:
    """Compare predicted risk with the real default rate in equal-sized groups."""
    table = pd.DataFrame({"predicted": risk, "actual": y.to_numpy()})
    group = pd.qcut(risk, N_BINS, labels=False) + 1
    return table.groupby(group).mean().rename_axis("group")


def approval_cutoff(risk: np.ndarray, approval_rate: float) -> float:
    """Return the risk below which the given share of applicants falls."""
    return float(np.quantile(risk, approval_rate))


def default_rate_if_approved(
    risk: np.ndarray, y: pd.Series, approval_rate: float
) -> float:
    """Approve the lowest-risk applicants and return their share of Bad."""
    n_approved = round(approval_rate * len(y))
    approved = np.argsort(risk, kind="stable")[:n_approved]
    return float(y.to_numpy()[approved].mean())


def plot_calibration(table: pd.DataFrame, path: str) -> None:
    """Save the calibration plot."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    ax.plot(table["predicted"], table["actual"], marker="o", label="Tuned XGBoost")
    ax.set(xlabel="Predicted risk", ylabel="Actual default rate", title="Calibration")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Check calibration, compare approval rules and save the cutoff."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)

    risks = {
        "Tuned XGBoost": predict_out_of_fold(
            build_tuned_model(CACHE_DIR), X_train, y_train
        ),
        "Logistic regression": predict_out_of_fold(build_logistic(), X_train, y_train),
        "Bureau score only": -X_train["ExternalRiskEstimate"].to_numpy(),
    }
    risk = risks["Tuned XGBoost"]

    table = calibration_table(risk, y_train)
    logger.info("Calibration\n%s", table.round(3))
    logger.info("Brier score: %.4f", brier_score_loss(y_train, risk))

    logger.info("Default rate, everyone approved: %.1f%%", 100 * y_train.mean())
    for name, values in risks.items():
        rate = default_rate_if_approved(values, y_train, APPROVAL_RATE)
        logger.info(
            "Default rate, best %.0f%% by %s: %.1f%%",
            100 * APPROVAL_RATE,
            name,
            100 * rate,
        )

    policy = {
        "approval_rate": APPROVAL_RATE,
        "cutoff": round(approval_cutoff(risk, APPROVAL_RATE), 4),
    }
    Path(POLICY_PATH).write_text(json.dumps(policy, indent=2) + "\n")
    plot_calibration(table, CALIBRATION_PLOT_PATH)
    logger.info("Approve when risk is at or below %.4f", policy["cutoff"])


if __name__ == "__main__":
    main()
