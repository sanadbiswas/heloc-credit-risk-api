"""Shared test data. pytest finds this file by its name."""

import pytest
from fastapi.testclient import TestClient

from heloc_risk.api import app
from heloc_risk.schemas import Applicant


@pytest.fixture
def applicant() -> dict[str, float]:
    """Return the example applicant from the API page."""
    return {name: field.examples[0] for name, field in Applicant.model_fields.items()}


@pytest.fixture
def client() -> TestClient:
    """Return a client that calls the API without starting a server."""
    return TestClient(app)
