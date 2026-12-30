import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

BASE = Path("data/processed/v3_1/temporal")
SPLIT = BASE / "splits"

# Three feature datasets
DATASETS = {
    "baseline_11": BASE / "historical_features_v3_1.csv",
    "advanced_25": BASE / "historical_features_extended_v3_1.csv",
    "enhanced_27": BASE / "historical_features_model_v3_1.csv",
}

OUTCOMES = BASE / "future_outcomes_v3_1.csv"

TRAIN_IDS_FILE = SPLIT / "train_account_ids.csv"
TEST_IDS_FILE = SPLIT / "test_account_ids.csv"

OUTPUT_DIR = BASE / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_account_ids(path):
    ids = pd.read_csv(path)

    if ids.shape[1] != 1:
        raise ValueError(
            f"Expected one ID column in {path}, "
            f"found {ids.shape[1]} columns."
        )

    return ids.iloc[:, 0].astype(str).tolist()


# --------------------------------------------------
# 1. Load existing split
# --------------------------------------------------

train_ids = load_account_ids(TRAIN_IDS_FILE)
test_ids = load_account_ids(TEST_IDS_FILE)

if set(train_ids) & set(test_ids):
    raise ValueError("Train/test account overlap detected.")

print("\nSPLIT VALIDATION")
print("=" * 65)
print(f"Training accounts: {len(train_ids)}")
print(f"Testing accounts:  {len(test_ids)}")

# --------------------------------------------------
# 2. Load target outcomes
# --------------------------------------------------

outcomes = pd.read_csv(OUTCOMES)

target_data = outcomes[
    ["account_ref", "target"]
].copy()

target_data["account_ref"] = (
    target_data["account_ref"].astype(str)
)

if target_data["account_ref"].duplicated().any():
    raise ValueError("Duplicate account IDs in outcomes.")

# --------------------------------------------------
# 3. Define experiments
# --------------------------------------------------

experiments = []

for dataset_name, dataset_path in DATASETS.items():

    df = pd.read_csv(dataset_path)

    df["account_ref"] = df["account_ref"].astype(str)

    if df["account_ref"].duplicated().any():
        raise ValueError(
            f"Duplicate account IDs in {dataset_name}"
        )

    df = df.merge(
        target_data,
        on="account_ref",
        how="inner",
        validate="one_to_one",
    )

    if len(df) != 1000:
        raise ValueError(
            f"{dataset_name}: expected 1000 rows, "
            f"found {len(df)}"
        )

    if df.isna().any().any():
        raise ValueError(
            f"Missing values found in {dataset_name}"
        )

    excluded = {"account_ref", "target"}

    feature_columns = [
        col for col in df.columns
        if col not in excluded
    ]

    X = df[feature_columns]
    y = df["target"]

    train = df[df["account_ref"].isin(train_ids)]
    test = df[df["account_ref"].isin(test_ids)]

    if len(train) != len(train_ids):
        raise ValueError(
            f"Training ID mismatch in {dataset_name}"
        )

    if len(test) != len(test_ids):
        raise ValueError(
            f"Testing ID mismatch in {dataset_name}"
        )

    X_train = train[feature_columns]
    X_test = test[feature_columns]

    y_train = train["target"]
    y_test = test["target"]

    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training set must contain both classes.")

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Test set must contain both classes.")

    for weight in [None, "balanced"]:

        experiments.append({
            "name": dataset_name,
            "weight": weight,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "features": feature_columns,
        })

# --------------------------------------------------
# 4. Train and evaluate
# --------------------------------------------------

results = []
prediction_files = []

for experiment in experiments:

    name = experiment["name"]
    weight = experiment["weight"]

    print(f"\nTraining: {name} | class_weight={weight}")

    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=3000,
                random_state=42,
                class_weight=weight,
            ),
        ),
    ])

    model.fit(
        experiment["X_train"],
        experiment["y_train"],
    )

    predictions = model.predict(
        experiment["X_test"]
    )

    probabilities = model.predict_proba(
        experiment["X_test"]
    )[:, 1]

    y_test = experiment["y_test"]

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    result = {
        "dataset": name,
        "class_weight": str(weight),
        "feature_count": len(experiment["features"]),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "pr_auc": average_precision_score(
            y_test, probabilities
        ),
        "tn": cm[0, 0],
        "fp": cm[0, 1],
        "fn": cm[1, 0],
        "tp": cm[1, 1],
    }

    results.append(result)

    predictions_df = pd.DataFrame({
        "account_ref": (
            experiment["X_test"].index
        ),
        "actual": y_test.values,
        "predicted": predictions,
        "suspicious_probability": probabilities,
    })

    # Use account IDs in output rather than dataframe indexes.
    test_accounts = pd.read_csv(TEST_IDS_FILE)
    # predictions_df["account_ref"] = (
    #     test_accounts.iloc[:, 0].astype(str).values
    # )

    predictions_df = pd.DataFrame({
    "account_ref": test["account_ref"].values,
    "actual": y_test.values,
    "predicted": predictions,
    "suspicious_probability": probabilities,
})

    filename = (
        f"{name}_{str(weight).lower()}_predictions.csv"
    )

    prediction_path = OUTPUT_DIR / filename

    predictions_df.to_csv(
        prediction_path,
        index=False,
    )

    prediction_files.append(prediction_path)

# --------------------------------------------------
# 5. Display and save comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print("=" * 110)

print(
    results_df.round(4).to_string(index=False)
)

results_path = OUTPUT_DIR / "model_comparison.csv"

results_df.to_csv(
    results_path,
    index=False,
)

print("\nCONFUSION MATRIX DETAILS")
print("=" * 65)

for _, row in results_df.iterrows():

    print(
        f"\n{row['dataset']} | "
        f"class_weight={row['class_weight']}"
    )

    print(
        f"TN={row['tn']} | FP={row['fp']} | "
        f"FN={row['fn']} | TP={row['tp']}"
    )

print("\nCOMPARISON COMPLETED")
print(f"Results: {results_path}")
print(f"Prediction files: {len(prediction_files)}")
