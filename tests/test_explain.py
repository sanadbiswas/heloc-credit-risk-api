"""Tests for the reason codes."""

import numpy as np
import pandas as pd
import pytest

from heloc_risk.api import load_model
from heloc_risk.config import MAX_REASONS
from heloc_risk.explain import REASON_TEXTS, feature_contributions, top_reasons


@pytest.fixture
def row(applicant: dict) -> pd.DataFrame:
    """Return the example applicant as a one-row table."""
    return pd.DataFrame([applicant])


def test_every_model_feature_has_a_reason_text(row: pd.DataFrame) -> None:
    contributions = feature_contributions(load_model(), row)

    assert set(contributions.index) == set(REASON_TEXTS)


def test_contributions_explain_the_difference_in_risk(row: pd.DataFrame) -> None:
    """The change in log-odds must equal the change in the contributions."""
    model = load_model()
    risky = row.assign(ExternalRiskEstimate=55)
    risks = [model.predict_proba(r)[0, 1] for r in (row, risky)]
    log_odds = [np.log(p / (1 - p)) for p in risks]
    totals = [feature_contributions(model, r).sum() for r in (row, risky)]

    assert totals[1] - totals[0] == pytest.approx(log_odds[1] - log_odds[0], abs=1e-3)


def test_reasons_are_limited(row: pd.DataFrame) -> None:
    assert len(top_reasons(load_model(), row)) <= MAX_REASONS
