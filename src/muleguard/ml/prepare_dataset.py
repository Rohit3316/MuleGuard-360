
from pathlib import Path

import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/v2/mule_account_ml_dataset_v2.csv"
)

OUTPUT_DIR = Path("data/processed/v2/ml")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

print("\nDATASET LOADED")
print("----------------")
print("Shape:", df.shape)


# --------------------------------------------------
# 2. SEPARATE IDENTIFIER AND TARGET
# --------------------------------------------------

account_ids = df["account_ref"].copy()
y = df["synthetic_label"].copy()

X = df.drop(
    columns=["account_ref", "synthetic_label"]
)


# --------------------------------------------------
# 3. REMOVE CONSTANT FEATURES
# --------------------------------------------------

constant_features = X.columns[
    X.nunique(dropna=False) <= 1
].tolist()

X = X.drop(columns=constant_features)

print("\nCONSTANT FEATURES REMOVED")
print("--------------------------")
print(constant_features)


# --------------------------------------------------
# 4. IDENTIFY HEURISTIC FEATURES
# --------------------------------------------------

heuristic_features = [
    "many_incoming_flag",
    "many_outgoing_flag",
    "high_pass_through_flag",
    "rapid_pass_through_flag",
    "risk_score",
]

heuristic_features = [
    col for col in heuristic_features
    if col in X.columns
]

print("\nHEURISTIC FEATURES")
print("------------------")
print(heuristic_features)


# --------------------------------------------------
# 5. DATA QUALITY VALIDATION
# --------------------------------------------------

print("\nDATA QUALITY")
print("------------")

print("Missing values:", X.isnull().sum().sum())

numeric_X = X.select_dtypes(include=np.number)

print(
    "Infinite values:",
    np.isinf(numeric_X).sum().sum()
)

print("Duplicate account IDs:", account_ids.duplicated().sum())

assert X.isnull().sum().sum() == 0
assert np.isinf(numeric_X).sum().sum() == 0
assert account_ids.duplicated().sum() == 0

assert set(y.unique()).issubset({0, 1})


# --------------------------------------------------
# 6. CLASS DISTRIBUTION
# --------------------------------------------------

print("\nCLASS DISTRIBUTION")
print("------------------")

class_counts = y.value_counts().sort_index()

print(class_counts)

print("\nCLASS PERCENTAGES")
print("-----------------")

print(
    (y.value_counts(normalize=True) * 100)
    .sort_index()
    .round(2)
)


# --------------------------------------------------
# 7. FEATURE GROUPS
# --------------------------------------------------

X_baseline = X.copy()

X_without_heuristics = X.drop(
    columns=heuristic_features
)

print("\nFEATURE COUNTS")
print("--------------")

print("All predictors:", X_baseline.shape[1])
print("Without heuristic features:", X_without_heuristics.shape[1])


# --------------------------------------------------
# 8. SAVE PREPARED DATASETS
# --------------------------------------------------

prepared = pd.concat(
    [account_ids, X_baseline, y],
    axis=1
)

prepared_without_heuristics = pd.concat(
    [account_ids, X_without_heuristics, y],
    axis=1
)

prepared.to_csv(
    OUTPUT_DIR / "ml_dataset_with_heuristics.csv",
    index=False
)

prepared_without_heuristics.to_csv(
    OUTPUT_DIR / "ml_dataset_without_heuristics.csv",
    index=False
)

print("\nFILES SAVED")
print("-----------")

print(
    OUTPUT_DIR / "ml_dataset_with_heuristics.csv"
)

print(
    OUTPUT_DIR / "ml_dataset_without_heuristics.csv"
)


# --------------------------------------------------
# 9. FINAL SUMMARY
# --------------------------------------------------

print("\nFINAL SUMMARY")
print("-------------")

print("Accounts:", len(df))
print("Positive labels:", int((y == 1).sum()))
print("Negative labels:", int((y == 0).sum()))
print("Removed constant features:", constant_features)

print("\nDay 12 dataset preparation completed!")
