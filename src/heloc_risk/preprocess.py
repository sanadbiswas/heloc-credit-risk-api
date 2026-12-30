"""Preprocessing driven by the data dictionary."""

from typing import Self

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from heloc_risk.config import SPECIAL_CODES, VALID_RANGES


class DataDictionaryCleaner(TransformerMixin, BaseEstimator):
    """Turn values outside the data dictionary into missing values.

    Each known special code also gets a 0/1 flag column, so its meaning is kept.
    """

    def __init__(self, valid_ranges=VALID_RANGES, codes=SPECIAL_CODES) -> None:
        self.valid_ranges = valid_ranges
        self.codes = codes

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Remember which codes appear in which columns of the training data."""
        self.flags_ = [
            (col, code)
            for col in self.valid_ranges
            for code in self.codes
            if (X[col] == code).any()
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the cleaned columns followed by the flag columns."""
        check_is_fitted(self, "flags_")
        cleaned = X.copy()
        for col, (low, high) in self.valid_ranges.items():
            upper = float("inf") if high is None else high
            cleaned[col] = X[col].where(X[col].between(low, upper))
        flags = pd.DataFrame(
            {
                f"{col}_is_{abs(code)}": (X[col] == code).astype(int)
                for col, code in self.flags_
            },
            index=X.index,
        )
        return pd.concat([cleaned, flags], axis=1)
