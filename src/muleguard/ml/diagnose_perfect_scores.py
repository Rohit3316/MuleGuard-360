
import pandas as pd
import numpy as np

from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

path = "data/processed/v2/ml/ml_dataset_without_heuristics.csv"

df = pd.read_csv(path)

X = df.drop(columns=["account_ref", "synthetic_label"])
y = df["synthetic_label"]

print("\nDATASET")
print("-------")
print("Shape:", df.shape)
print("Features:", X.shape[1])


# --------------------------------------------------
# 2. FEATURE CORRELATION WITH TARGET
# --------------------------------------------------

print("\n1. FEATURE CORRELATION WITH TARGET")
print("-----------------------------------")

correlations = (
    X.corrwith(y)
    .abs()
    .sort_values(ascending=False)
)

print(correlations.to_string())


# --------------------------------------------------
# 3. INDIVIDUAL FEATURE AUC
# --------------------------------------------------

print("\n2. INDIVIDUAL FEATURE AUC")
print("-------------------------")

auc_results = []

for column in X.columns:

    values = X[column]

    try:
        auc = roc_auc_score(y, values)

        # AUC below 0.5 can indicate reverse ordering.
        auc = max(auc, 1 - auc)

        auc_results.append({
            "feature": column,
            "individual_auc": auc,
            "normal_mean": values[y == 0].mean(),
            "suspicious_mean": values[y == 1].mean(),
            "normal_min": values[y == 0].min(),
            "normal_max": values[y == 0].max(),
            "suspicious_min": values[y == 1].min(),
            "suspicious_max": values[y == 1].max(),
        })

    except ValueError:
        pass

auc_df = pd.DataFrame(auc_results)

auc_df = auc_df.sort_values(
    "individual_auc",
    ascending=False
)

print(auc_df.round(4).to_string(index=False))


# --------------------------------------------------
# 4. PERFECT INDIVIDUAL SEPARATION CHECK
# --------------------------------------------------

print("\n3. PERFECT INDIVIDUAL SEPARATION")
print("--------------------------------")

perfect_features = []

for _, row in auc_df.iterrows():

    normal_min = row["normal_min"]
    normal_max = row["normal_max"]

    suspicious_min = row["suspicious_min"]
    suspicious_max = row["suspicious_max"]

    separated = (
        normal_max < suspicious_min
        or suspicious_max < normal_min
    )

    if separated:
        perfect_features.append(row["feature"])

print(
    perfect_features
    if perfect_features
    else "No single feature perfectly separates both classes."
)


# --------------------------------------------------
# 5. MUTUAL INFORMATION
# --------------------------------------------------

print("\n4. MUTUAL INFORMATION")
print("---------------------")

mi_values = mutual_info_classif(
    X,
    y,
    random_state=42
)

mi_df = pd.DataFrame({
    "feature": X.columns,
    "mutual_information": mi_values
}).sort_values(
    "mutual_information",
    ascending=False
)

print(mi_df.round(4).to_string(index=False))


# --------------------------------------------------
# 6. STRATIFIED CROSS VALIDATION
# --------------------------------------------------

print("\n5. FIVE-FOLD STRATIFIED CROSS VALIDATION")
print("----------------------------------------")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(max_iter=2000)
    )
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=cv,
    scoring="f1"
)

print("Fold F1 scores:", scores.round(4))
print("Mean F1:", round(scores.mean(), 4))
print("Standard deviation:", round(scores.std(), 4))


# --------------------------------------------------
# 7. FINAL CHECK
# --------------------------------------------------

print("\n6. TARGET DISTRIBUTION")
print("----------------------")

print(y.value_counts())

print("\nDIAGNOSTIC INVESTIGATION COMPLETED")
