"""Data exploration behind the choices in config.py."""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from config import BAD_LABEL, DATA_ID, RANDOM_STATE, SPECIAL_CODES, TARGET, TEST_SIZE

df = fetch_openml(data_id=DATA_ID, as_frame=True).frame
X = df.drop(columns=TARGET).astype(float)
y = (df[TARGET] == BAD_LABEL).astype(int)

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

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