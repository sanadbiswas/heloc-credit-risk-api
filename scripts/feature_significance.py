"""Run the permutation test once on the training data and save the p-values."""

from pathlib import Path

from heloc_risk.data import load_data, split_data
from heloc_risk.feature_selection import SignificantFeatureSelector
from heloc_risk.preprocess import DataDictionaryCleaner

OUTPUT_PATH = Path("reports/feature_pvalues.csv")

X, y = load_data()
X_train, _, y_train, _ = split_data(X, y)

X_clean = DataDictionaryCleaner().fit_transform(X_train)
selector = SignificantFeatureSelector().fit(X_clean, y_train)

table = selector.result_.to_frame()
table["selected"] = table["feature"].isin(X_clean.columns[selector.get_support()])
print(table[["feature", "observed_total_gain", "p_value", "selected"]].to_string())
print(f"Selected {table['selected'].sum()} of {len(table)} columns")

OUTPUT_PATH.parent.mkdir(exist_ok=True)
table.to_csv(OUTPUT_PATH, index=False)
