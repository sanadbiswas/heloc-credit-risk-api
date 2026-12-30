"""Data exploration behind the choices in config.py."""

import pandas as pd

from heloc_risk.config import SPECIAL_CODES
from heloc_risk.data import load_data, split_data

X, y = load_data()
X_train, _, y_train, _ = split_data(X, y)

# 1. How often does each special code appear?
code_counts = pd.DataFrame(
    {str(code): (X_train == code).sum() for code in SPECIAL_CODES}
)
print(code_counts[code_counts.sum(axis=1) > 0])

# 2. What is the range of each feature?
pd.set_option("display.max_rows", None)
print(X_train.describe().T[["min", "max"]])

# 3. Are burden values above 100 real? 74 applicants, 89% Bad, so yes.
over_limit = X_train["NetFractionRevolvingBurden"] > 100
print(over_limit.sum(), y_train[over_limit].mean())
