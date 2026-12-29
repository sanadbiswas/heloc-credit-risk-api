"""Load the HELOC data and split it into training and test sets."""

from preprocess import DataDictionaryCleaner
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from config import (
    BAD_LABEL,
    CAT_FEATURES,
    DATA_ID,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    VALID_RANGES,
)

data = fetch_openml(data_id=DATA_ID, as_frame=True)
df = data.frame

X = df.drop(columns=TARGET)
num_features = [col for col in X.columns if col not in CAT_FEATURES]

X = X.astype({col: float for col in num_features})
for col in CAT_FEATURES:
    X[col] = X[col].astype("category")

y = (df[TARGET] == BAD_LABEL).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

print(X_train.shape, X_test.shape)
print(y_train.mean(), y_test.mean())
print(set(X.columns) == set(VALID_RANGES))



cleaner = DataDictionaryCleaner()
X_train_clean = cleaner.fit_transform(X_train)
X_test_clean = cleaner.transform(X_test)

print(X_train_clean.shape, X_test_clean.shape)
print(cleaner.flags_)