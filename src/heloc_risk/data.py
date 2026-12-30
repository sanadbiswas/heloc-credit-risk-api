"""Load and split the HELOC data."""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from heloc_risk.config import (
    BAD_LABEL,
    CAT_FEATURES,
    DATA_ID,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Download the data and return the features and the target (1 = Bad)."""
    df = fetch_openml(data_id=DATA_ID, as_frame=True).frame
    X = df.drop(columns=TARGET)
    num_features = [col for col in X.columns if col not in CAT_FEATURES]
    X = X.astype({col: float for col in num_features})
    for col in CAT_FEATURES:
        X[col] = X[col].astype("category")
    y = (df[TARGET] == BAD_LABEL).astype(int)
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into training and test sets with the same share of Bad."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
