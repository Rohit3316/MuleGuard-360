from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data/processed/v3_1/temporal/temporal_ml_dataset_v3_1.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/v3_1/temporal/splits"
)

TEST_SIZE = 0.20
RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("TEMPORAL V3.1 — TRAIN TEST SPLIT")
print("=" * 60)

print("Dataset shape:", df.shape)
print("Target distribution:")
print(df["target"].value_counts().sort_index())


# --------------------------------------------------
# VALIDATE INPUT
# --------------------------------------------------

assert "account_ref" in df.columns
assert "target" in df.columns
assert df["account_ref"].is_unique
assert df["target"].notna().all()

assert set(df["target"].unique()).issubset({0, 1})

# IDs are metadata, never model predictors.
X = df.drop(columns=["account_ref", "target"])
y = df["target"].astype(int)

account_ids = df["account_ref"]

assert X.select_dtypes(exclude="number").empty, (
    "Non-numeric feature columns found"
)

assert X.columns.is_unique
assert X.isna().sum().sum() == 0


# --------------------------------------------------
# STRATIFIED TRAIN TEST SPLIT
# --------------------------------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    ids_train,
    ids_test
) = train_test_split(
    X,
    y,
    account_ids,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# --------------------------------------------------
# VALIDATE SPLIT
# --------------------------------------------------

train_ids = set(ids_train)
test_ids = set(ids_test)

assert train_ids.isdisjoint(test_ids), (
    "Account ID overlap between train and test"
)

assert len(X_train) + len(X_test) == len(df)

assert len(X_train) == 800
assert len(X_test) == 200

assert y_train.value_counts().to_dict() == {
    0: 720,
    1: 80
}

assert y_test.value_counts().to_dict() == {
    0: 180,
    1: 20
}


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

X_train.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_test.to_csv(
    OUTPUT_DIR / "X_test.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False,
    header=["target"]
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False,
    header=["target"]
)

ids_train.to_frame(
    name="account_ref"
).to_csv(
    OUTPUT_DIR / "train_account_ids.csv",
    index=False
)

ids_test.to_frame(
    name="account_ref"
).to_csv(
    OUTPUT_DIR / "test_account_ids.csv",
    index=False
)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\nSPLIT COMPLETED")
print("=" * 60)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())

print("\nTraining positive rate:", round(y_train.mean(), 4))
print("Testing positive rate:", round(y_test.mean(), 4))

print("\nAccount overlap:", len(train_ids.intersection(test_ids)))

print("\nFeature count:", X_train.shape[1])

print("\nSaved files:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file.name)

print("\nAll split validations passed.")
