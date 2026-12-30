"""Tests for the API."""

import pytest
from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_good_applicant_is_approved(client: TestClient, applicant: dict) -> None:
    answer = client.post("/predict", json=applicant).json()

    assert answer["decision"] == "approve"
    assert 0 <= answer["risk"] <= answer["cutoff"]


def test_risky_applicant_is_declined_with_reasons(
    client: TestClient, applicant: dict
) -> None:
    applicant |= {"ExternalRiskEstimate": 55, "NetFractionRevolvingBurden": 90}

    answer = client.post("/predict", json=applicant).json()

    assert answer["decision"] == "decline"
    assert answer["risk"] > answer["cutoff"]
    assert "Card balances compared with credit limits" in answer["reasons"]


def test_no_bureau_record_goes_to_a_person(client: TestClient, applicant: dict) -> None:
    no_record = dict.fromkeys(applicant, -9)

    answer = client.post("/predict", json=no_record).json()

    assert answer["decision"] == "manual_review"
    assert answer["risk"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ExternalRiskEstimate", 250),
        ("PercentTradesNeverDelq", 101),
        ("AverageMInFile", -5),
        ("NumInqLast6M", "many"),
        ("SpellingMistake", 1),
    ],
)
def test_bad_input_is_refused(
    client: TestClient, applicant: dict, field: str, value: object
) -> None:
    applicant[field] = value

    assert client.post("/predict", json=applicant).status_code == 422


def test_missing_field_is_refused(client: TestClient, applicant: dict) -> None:
    del applicant["NumInqLast6M"]

    assert client.post("/predict", json=applicant).status_code == 422


@pytest.mark.parametrize("code", [-7, -8, -9])
def test_special_codes_are_allowed(
    client: TestClient, applicant: dict, code: int
) -> None:
    applicant["MSinceMostRecentDelq"] = code

    assert client.post("/predict", json=applicant).status_code == 200
