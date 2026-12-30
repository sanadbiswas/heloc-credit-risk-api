"""Train and compare credit-risk models on the HELOC data."""

from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import (
    BAD_LABEL,
    CAT_FEATURES,
    DATA_ID,
    N_SPLITS,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    VALID_RANGES,
)
from preprocess import DataDictionaryCleaner

# Load the data
data = fetch_openml(data_id=DATA_ID, as_frame=True)
df = data.frame

X = df.drop(columns=TARGET)
num_features = [col for col in X.columns if col not in CAT_FEATURES]

X = X.astype({col: float for col in num_features})
for col in CAT_FEATURES:
    X[col] = X[col].astype("category")

y = (df[TARGET] == BAD_LABEL).astype(int)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

print(X_train.shape, X_test.shape)
print(y_train.mean(), y_test.mean())
print(set(X.columns) == set(VALID_RANGES))

# Define the models
models = {
    "Logistic regression": Pipeline(
        [
            ("cleaner", DataDictionaryCleaner()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    ),
    "XGBoost": Pipeline(
        [
            ("cleaner", DataDictionaryCleaner()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.05,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
}

# Compare them with cross-validation on the training data
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"{name}: {scores.mean():.4f} (std {scores.std():.4f})")