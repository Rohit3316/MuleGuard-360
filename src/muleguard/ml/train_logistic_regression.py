
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path("data/processed/v2/ml/splits")
MODEL_DIR = Path("models/logistic_regression")
RESULT_DIR = Path("reports/logistic_regression")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. DATASET VARIANTS AND EXPERIMENTS
# --------------------------------------------------

variants = [
    "with_heuristics",
    "without_heuristics",
]

class_weight_options = [
    None,
    "balanced",
]

all_results = []


# --------------------------------------------------
# 3. TRAIN AND EVALUATE
# --------------------------------------------------

for variant in variants:

    print("\n" + "=" * 65)
    print(f"DATASET: {variant.upper()}")
    print("=" * 65)

    data_dir = BASE_DIR / variant

    # Load training and testing data.
    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test = pd.read_csv(data_dir / "X_test.csv")

    y_train = pd.read_csv(data_dir / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(data_dir / "y_test.csv").iloc[:, 0]

    # Check that feature columns match.
    assert list(X_train.columns) == list(X_test.columns)

    for class_weight in class_weight_options:

        experiment = (
            "balanced"
            if class_weight == "balanced"
            else "default"
        )

        model_name = f"{variant}_{experiment}"

        print("\n" + "-" * 65)
        print("MODEL:", model_name)
        print("-" * 65)

        # --------------------------------------------------
        # 4. BUILD PIPELINE
        # --------------------------------------------------

        pipeline = Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight=class_weight,
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

        # Scaling is fitted only on training data.
        pipeline.fit(X_train, y_train)

        # --------------------------------------------------
        # 5. PREDICTIONS
        # --------------------------------------------------

        y_pred = pipeline.predict(X_test)

        # Probability of suspicious class (class 1).
        y_probability = pipeline.predict_proba(X_test)[:, 1]

        # --------------------------------------------------
        # 6. EVALUATION METRICS
        # --------------------------------------------------

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        pr_auc = average_precision_score(
            y_test,
            y_probability,
        )

        roc_auc = roc_auc_score(
            y_test,
            y_probability,
        )

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1],
        )

        tn, fp, fn, tp = cm.ravel()

        print("\nEVALUATION METRICS")
        print("------------------")

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"PR-AUC   : {pr_auc:.4f}")
        print(f"ROC-AUC  : {roc_auc:.4f}")

        print("\nCONFUSION MATRIX")
        print("----------------")
        print(cm)

        print("\nCONFUSION MATRIX INTERPRETATION")
        print("--------------------------------")
        print("True Negatives :", tn)
        print("False Positives:", fp)
        print("False Negatives:", fn)
        print("True Positives :", tp)

        print("\nCLASSIFICATION REPORT")
        print("---------------------")

        print(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["Normal", "Suspicious"],
                zero_division=0,
            )
        )

        # --------------------------------------------------
        # 7. SAVE MODEL
        # --------------------------------------------------

        model_path = MODEL_DIR / f"{model_name}.joblib"

        joblib.dump(pipeline, model_path)

        # --------------------------------------------------
        # 8. SAVE PREDICTIONS
        # --------------------------------------------------

        ids_test = pd.read_csv(
            data_dir / "test_account_ids.csv"
        ).iloc[:, 0]

        predictions = pd.DataFrame(
            {
                "account_ref": ids_test,
                "actual_label": y_test.reset_index(drop=True),
                "predicted_label": y_pred,
                "suspicious_probability": y_probability,
            }
        )

        predictions.to_csv(
            RESULT_DIR / f"{model_name}_predictions.csv",
            index=False,
        )

        # --------------------------------------------------
        # 9. STORE RESULTS
        # --------------------------------------------------

        result = {
            "model": model_name,
            "dataset": variant,
            "class_weight": experiment,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "pr_auc": float(pr_auc),
            "roc_auc": float(roc_auc),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }

        all_results.append(result)

        print("\nSaved model:", model_path)


# --------------------------------------------------
# 10. SAVE EXPERIMENT COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    RESULT_DIR / "logistic_regression_comparison.csv",
    index=False,
)

with open(
    RESULT_DIR / "logistic_regression_comparison.json",
    "w",
) as file:
    json.dump(all_results, file, indent=4)


# --------------------------------------------------
# 11. DISPLAY FINAL COMPARISON
# --------------------------------------------------

print("\n" + "=" * 85)
print("LOGISTIC REGRESSION EXPERIMENT COMPARISON")
print("=" * 85)

print(
    results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "pr_auc",
            "roc_auc",
        ]
    ].round(4).to_string(index=False)
)

print("\nDAY 14: LOGISTIC REGRESSION TRAINING COMPLETED!")
