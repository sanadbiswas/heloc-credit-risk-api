from sklearn.datasets import fetch_openml
data = fetch_openml(data_id = 45554, as_frame = True)
df = data.frame
print(df.shape)
print(df.head())

print(df.columns.tolist())


print(df.info())


print(df["RiskPerformance"].value_counts())