import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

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

train_ids = pd.read_csv(
    SPLIT / "train_account_ids.csv"
).iloc[:, 0].astype(str)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}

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
            scoring=scoring,
            n_jobs=-1,
        )

        result = {
            "dataset": dataset_name,
            "class_weight": str(weight),
            "features": len(feature_columns),
        }

        for metric in scoring:
            values = scores[f"test_{metric}"]

            result[f"{metric}_mean"] = values.mean()
            result[f"{metric}_std"] = values.std()

        results.append(result)

        print(
            f"Completed {dataset_name}, "
            f"class_weight={weight}"
        )

results_df = pd.DataFrame(results)

print("\n5-FOLD TRAINING CROSS-VALIDATION")
print("=" * 110)

print(results_df.round(4).to_string(index=False))

output = BASE / "model_comparison" / "cross_validation_results.csv"

results_df.to_csv(output, index=False)

print(f"\nSaved: {output}")
