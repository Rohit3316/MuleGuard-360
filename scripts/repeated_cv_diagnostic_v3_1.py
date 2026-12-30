import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
)

BASE = Path("data/processed/v3_1/temporal")
SPLIT = BASE / "splits"

DATASETS = {
    "baseline_11": BASE / "historical_features_v3_1.csv",
    "advanced_25": BASE / "historical_features_extended_v3_1.csv",
    "enhanced_27": BASE / "historical_features_model_v3_1.csv",
}

outcomes = pd.read_csv(
    BASE / "future_outcomes_v3_1.csv"
)

train_ids = set(
    pd.read_csv(
        SPLIT / "train_account_ids.csv"
    ).iloc[:, 0].astype(str)
)

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42,
)

results = []

for dataset_name, path in DATASETS.items():

    df = pd.read_csv(path)

    df["account_ref"] = df["account_ref"].astype(str)

    df = df.merge(
        outcomes[["account_ref", "target"]],
        on="account_ref",
        how="inner",
        validate="one_to_one",
    )

    df = df[
        df["account_ref"].isin(train_ids)
    ].copy()

    feature_columns = [
        col for col in df.columns
        if col not in ["account_ref", "target"]
    ]

    X = df[feature_columns]
    y = df["target"]

    for weight in [None, "balanced"]:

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

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "pr_auc": "average_precision",
                "f1": "f1",
            },
            return_train_score=True,
            n_jobs=-1,
        )

        results.append({
            "dataset": dataset_name,
            "class_weight": str(weight),
            "features": len(feature_columns),
            "train_auc_mean": scores["train_roc_auc"].mean(),
            "validation_auc_mean": scores["test_roc_auc"].mean(),
            "validation_auc_std": scores["test_roc_auc"].std(),
            "train_pr_auc_mean": scores["train_pr_auc"].mean(),
            "validation_pr_auc_mean": scores["test_pr_auc"].mean(),
            "validation_f1_mean": scores["test_f1"].mean(),
        })

        print(
            f"Completed {dataset_name}, "
            f"class_weight={weight}"
        )

results_df = pd.DataFrame(results)

print("\nREPEATED 5-FOLD CROSS-VALIDATION")
print("=" * 110)
print(results_df.round(4).to_string(index=False))

output = (
    BASE / "model_comparison" /
    "repeated_cv_diagnostic.csv"
)

results_df.to_csv(output, index=False)

print(f"\nSaved: {output}")
