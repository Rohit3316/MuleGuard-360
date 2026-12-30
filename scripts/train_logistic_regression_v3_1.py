from pathlib import Path
import json

import joblib
import pandas as pd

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
    classification_report
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

SPLIT_DIR = (
    BASE_DIR / "data/processed/v3_1/temporal/splits"
)

OUTPUT_DIR = (
    BASE_DIR / "data/processed/v3_1/temporal/models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD TRAINING AND TEST DATA
# --------------------------------------------------

X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")

y_train = pd.read_csv(SPLIT_DIR / "y_train.csv")["target"]
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv")["target"]

test_ids = pd.read_csv(
    SPLIT_DIR / "test_account_ids.csv"
)["account_ref"]

print("MULEGUARD 360 — LOGISTIC REGRESSION")
print("=" * 65)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

assert list(X_train.columns) == list(X_test.columns)
assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)
assert len(X_test) == len(test_ids)

assert X_train.isna().sum().sum() == 0
assert X_test.isna().sum().sum() == 0

assert X_train.select_dtypes(exclude="number").empty
assert X_test.select_dtypes(exclude="number").empty


# --------------------------------------------------
# DEFINE EXPERIMENTS
# --------------------------------------------------

experiments = {
    "default": None,
    "balanced": "balanced"
}

all_metrics = {}


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

for experiment_name, class_weight in experiments.items():

    print("\n" + "=" * 65)
    print("EXPERIMENT:", experiment_name.upper())
    print("=" * 65)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),

        ("model", LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE,
            class_weight=class_weight
        ))
    ])

    # Fit only on training data.
    pipeline.fit(X_train, y_train)

    # Predict on untouched test data.
    y_pred = pipeline.predict(X_test)

    y_probability = pipeline.predict_proba(X_test)[:, 1]

    # --------------------------------------------------
    # METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    pr_auc = average_precision_score(
        y_test, y_probability
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    metrics = {
        "experiment": experiment_name,
        "class_weight": class_weight,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "true_negative": int(cm[0, 0]),
        "false_positive": int(cm[0, 1]),
        "false_negative": int(cm[1, 0]),
        "true_positive": int(cm[1, 1])
    }

    all_metrics[experiment_name] = metrics

    print("\nCLASSIFICATION METRICS")
    print("-" * 45)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name:20s}: {value:.4f}")
        else:
            print(f"{name:20s}: {value}")

    print("\nCONFUSION MATRIX")
    print("Rows = Actual, Columns = Predicted")
    print("                 Predicted 0    Predicted 1")
    print(f"Actual 0         {cm[0, 0]:10d}    {cm[0, 1]:10d}")
    print(f"Actual 1         {cm[1, 0]:10d}    {cm[1, 1]:10d}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Suspicious"],
        zero_division=0
    ))

    # --------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------

    model_path = (
        OUTPUT_DIR
        / f"logistic_regression_{experiment_name}.joblib"
    )

    joblib.dump(pipeline, model_path)

    # --------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------

    predictions = pd.DataFrame({
        "account_ref": test_ids,
        "actual_target": y_test.reset_index(drop=True),
        "predicted_target": y_pred,
        "suspicious_probability": y_probability
    })

    predictions.to_csv(
        OUTPUT_DIR / f"predictions_{experiment_name}.csv",
        index=False
    )

    # --------------------------------------------------
    # SAVE STANDARDIZED MODEL COEFFICIENTS
    # --------------------------------------------------

    coefficients = pd.DataFrame({
        "feature": X_train.columns,
        "coefficient": pipeline.named_steps[
            "model"
        ].coef_[0]
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    coefficients.to_csv(
        OUTPUT_DIR / f"coefficients_{experiment_name}.csv",
        index=False
    )

    print("\nSaved model:", model_path)


# --------------------------------------------------
# SAVE COMPARISON REPORT
# --------------------------------------------------

comparison = pd.DataFrame(
    all_metrics.values()
)

comparison.to_csv(
    OUTPUT_DIR / "logistic_regression_comparison.csv",
    index=False
)

with open(
    OUTPUT_DIR / "logistic_regression_metrics.json",
    "w"
) as file:

    json.dump(
        all_metrics,
        file,
        indent=4
    )


# --------------------------------------------------
# FINAL COMPARISON
# --------------------------------------------------

print("\n\nMODEL COMPARISON")
print("=" * 65)

print(
    comparison[
        [
            "experiment",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "pr_auc"
        ]
    ].round(4).to_string(index=False)
)

print("\nAll experiments completed.")
print("Output directory:", OUTPUT_DIR)
