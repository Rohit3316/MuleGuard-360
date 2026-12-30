
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_DIR = Path("data/processed/v2/ml")
OUTPUT_DIR = Path("data/processed/v2/ml/splits")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD BOTH DATASET VARIANTS
# --------------------------------------------------

dataset_files = {
    "with_heuristics": (
        INPUT_DIR / "ml_dataset_with_heuristics.csv"
    ),
    "without_heuristics": (
        INPUT_DIR / "ml_dataset_without_heuristics.csv"
    ),
}


for variant, file_path in dataset_files.items():

    print("\n" + "=" * 55)
    print(f"PROCESSING: {variant.upper()}")
    print("=" * 55)

    df = pd.read_csv(file_path)

    # Keep account ID separate from model features.
    account_ids = df["account_ref"]

    X = df.drop(
        columns=["account_ref", "synthetic_label"]
    )

    y = df["synthetic_label"]

    # --------------------------------------------------
    # 3. STRATIFIED TRAIN TEST SPLIT
    # --------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
    ) = train_test_split(
        X,
        y,
        account_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # --------------------------------------------------
    # 4. VALIDATE SPLIT
    # --------------------------------------------------

    print("\nTRAINING DISTRIBUTION")
    print("---------------------")

    print(y_train.value_counts().sort_index())

    print("\nTESTING DISTRIBUTION")
    print("--------------------")

    print(y_test.value_counts().sort_index())

    print("\nDATASET SIZES")
    print("-------------")

    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)

    print("y_train:", y_train.shape)
    print("y_test :", y_test.shape)

    # Ensure no account appears in both sets.
    overlap = set(ids_train) & set(ids_test)

    assert len(overlap) == 0

    assert len(X_train) + len(X_test) == len(df)

    assert y_train.value_counts().to_dict() == {
        0: 360,
        1: 40,
    }

    assert y_test.value_counts().to_dict() == {
        0: 90,
        1: 10,
    }

    # --------------------------------------------------
    # 5. SAVE TRAINING AND TESTING FILES
    # --------------------------------------------------

    variant_dir = OUTPUT_DIR / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    # Save features and labels separately.
    X_train.to_csv(
        variant_dir / "X_train.csv",
        index=False,
    )

    X_test.to_csv(
        variant_dir / "X_test.csv",
        index=False,
    )

    y_train.to_csv(
        variant_dir / "y_train.csv",
        index=False,
    )

    y_test.to_csv(
        variant_dir / "y_test.csv",
        index=False,
    )

    # Save account references for traceability.
    ids_train.to_csv(
        variant_dir / "train_account_ids.csv",
        index=False,
    )

    ids_test.to_csv(
        variant_dir / "test_account_ids.csv",
        index=False,
    )

    print("\nFILES SAVED")
    print("-----------")

    print("Output directory:", variant_dir)

    print("\nSplit completed successfully!")


print("\n" + "=" * 55)
print("DAY 13: TRAIN/TEST SPLITTING COMPLETED")
print("=" * 55)
