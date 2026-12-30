
import pandas as pd
import numpy as np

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
    confusion_matrix
)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

features = pd.read_csv(
    "data/processed/v2/mule_account_ml_dataset_v2.csv"
)

labels = pd.read_csv(
    "data/synthetic/v2/account_labels_v2.csv"
)

df = features.merge(
    labels[["account_ref", "scenario_type"]],
    on="account_ref",
    how="left",
    validate="one_to_one"
)

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 2. REMOVE HEURISTIC FEATURES
# --------------------------------------------------

heuristic_columns = [
    "many_incoming_flag",
    "many_outgoing_flag",
    "high_pass_through_flag",
    "rapid_pass_through_flag",
    "risk_score"
]

excluded_columns = [
    "account_ref",
    "synthetic_label",
    "scenario_type"
] + heuristic_columns

feature_columns = [
    col for col in df.columns
    if col not in excluded_columns
]

X = df[feature_columns].copy()
y = df["synthetic_label"].copy()

print("Features:", len(feature_columns))
print("Class distribution:")
print(y.value_counts())


# --------------------------------------------------
# 3. SEPARATE NORMAL AND SUSPICIOUS ACCOUNTS
# --------------------------------------------------

normal_df = df[df["scenario_type"] == "NORMAL"].copy()

suspicious_df = df[
    df["scenario_type"] != "NORMAL"
].copy()

scenarios = sorted(
    suspicious_df["scenario_type"].unique()
)

# Create five fixed folds of normal accounts.
rng = np.random.default_rng(42)

normal_indices = rng.permutation(
    normal_df.index.to_numpy()
)

normal_folds = np.array_split(normal_indices, 5)


# --------------------------------------------------
# 4. LEAVE-ONE-SCENARIO-OUT EVALUATION
# --------------------------------------------------

results = []

for fold_number, held_scenario in enumerate(scenarios):

    print("\n" + "=" * 65)
    print("HELD-OUT SCENARIO:", held_scenario)
    print("=" * 65)

    # Hold out 90 normal accounts.
    test_normal_indices = normal_folds[fold_number]

    test_normal = normal_df.loc[
        test_normal_indices
    ]

    train_normal = normal_df.drop(
        index=test_normal_indices
    )

    # Hold out all accounts belonging to one scenario.
    test_suspicious = suspicious_df[
        suspicious_df["scenario_type"] == held_scenario
    ]

    train_suspicious = suspicious_df[
        suspicious_df["scenario_type"] != held_scenario
    ]

    # Combine training and test datasets.
    train_df = pd.concat(
        [train_normal, train_suspicious]
    )

    test_df = pd.concat(
        [test_normal, test_suspicious]
    )

    X_train = train_df[feature_columns]
    y_train = train_df["synthetic_label"]

    X_test = test_df[feature_columns]
    y_test = test_df["synthetic_label"]

    # Verify no account appears in both datasets.
    assert set(train_df["account_ref"]).isdisjoint(
        set(test_df["account_ref"])
    )

    print("Training accounts:", len(train_df))
    print("Testing accounts:", len(test_df))
    print("Training positives:", int(y_train.sum()))
    print("Testing positives:", int(y_test.sum()))

    # Train Logistic Regression.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    # Predictions.
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Metrics.
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("\nRESULTS")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))
    print("PR AUC   :", round(pr_auc, 4))
    print("\nConfusion Matrix:")
    print(cm)

    results.append({
        "held_out_scenario": held_scenario,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    })


# --------------------------------------------------
# 5. FINAL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("UNSEEN SCENARIO EVALUATION SUMMARY")
print("=" * 65)

print(results_df.to_string(index=False))

output_path = (
    "reports/logistic_regression/"
    "unseen_scenario_results.csv"
)

import os
os.makedirs(os.path.dirname(output_path), exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
