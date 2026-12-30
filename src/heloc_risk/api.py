"""The credit-risk API."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from sklearn.pipeline import Pipeline

from heloc_risk.config import MODEL_PATH, POLICY_PATH
from heloc_risk.explain import top_reasons
from heloc_risk.schemas import Applicant, Decision

app = FastAPI(title="HELOC Credit-Risk API", version="0.1.0")


@lru_cache
def load_model() -> Pipeline:
    """Load the saved model once and keep it in memory."""
    return joblib.load(MODEL_PATH)


@lru_cache
def load_cutoff() -> float:
    """Load the approval cutoff once."""
    return json.loads(Path(POLICY_PATH).read_text())["cutoff"]


@app.get("/health")
def health() -> dict[str, str]:
    """Say that the service is running and the model can be loaded."""
    load_model()
    return {"status": "ok"}


@app.post("/predict")
def predict(applicant: Applicant) -> Decision:
    """Score one applicant and explain the score."""
    cutoff = load_cutoff()
    if applicant.has_no_record():
        return Decision(
            decision="manual_review",
            risk=None,
            cutoff=cutoff,
            reasons=["No credit-bureau record"],
        )
    model = load_model()
    row = pd.DataFrame([applicant.model_dump()])
    risk = float(model.predict_proba(row)[0, 1])
    return Decision.from_risk(risk, cutoff, top_reasons(model, row))
