
import pandas as pd
import numpy as np

from sklearn.metrics import roc_auc_score

BASE = "data/processed/v3_1/temporal/"

features = pd.read_csv(
    BASE + "historical_features_extended_v3_1.csv"
)

outcomes = pd.read_csv(
    BASE + "future_outcomes_v3_1.csv"
)

df = features.merge(
    outcomes[["account_ref", "target", "scenario_type"]],
    on="account_ref",
    how="inner",
    validate="one_to_one"
)

original_features = [
    "total_transactions",
    "incoming_count",
    "outgoing_count",
    "total_incoming_amount",
    "total_outgoing_amount",
    "unique_counterparties",
    "average_transaction_amount",
    "max_transactions_24h",
    "net_flow",
    "inactivity_hours_at_cutoff",
    "historical_activity_days"
]

advanced_features = [
    col for col in features.columns
    if col not in original_features + ["account_ref"]
]

print("\nDATASET VALIDATION")
print("=" * 70)

print("Rows:", len(df))
print("Original predictors:", len(original_features))
print("Advanced predictors:", len(advanced_features))
print("Total predictors:", len(original_features) + len(advanced_features))
print("Target distribution:")
print(df["target"].value_counts())

print("\nADVANCED FEATURE CLASS COMPARISON")
print("=" * 70)

rows = []

for col in advanced_features:

    normal = df.loc[df["target"] == 0, col]
    suspicious = df.loc[df["target"] == 1, col]

    normal_mean = normal.mean()
    suspicious_mean = suspicious.mean()

    pooled_std = np.sqrt(
        (normal.var(ddof=1) + suspicious.var(ddof=1)) / 2
    )

    effect = (
        (suspicious_mean - normal_mean) / pooled_std
        if pooled_std > 0 else 0
    )

    auc = roc_auc_score(
        df["target"],
        df[col]
    )

    rows.append({
        "feature": col,
        "normal_mean": normal_mean,
        "suspicious_mean": suspicious_mean,
        "normal_median": normal.median(),
        "suspicious_median": suspicious.median(),
        "standardized_difference": effect,
        "absolute_effect": abs(effect),
        "raw_auc": auc,
        "directional_auc": max(auc, 1 - auc)
    })

results = pd.DataFrame(rows)

results = results.sort_values(
    "absolute_effect",
    ascending=False
)

print(
    results.round(4).to_string(index=False)
)

print("\nTOP FEATURES BY UNIVARIATE AUC")
print("=" * 70)

print(
    results.sort_values(
        "directional_auc",
        ascending=False
    )[
        [
            "feature",
            "raw_auc",
            "directional_auc",
            "standardized_difference"
        ]
    ].round(4).to_string(index=False)
)

print("\nRATIO FEATURE DISTRIBUTIONS")
print("=" * 70)

ratio_features = [
    "incoming_outgoing_count_ratio",
    "incoming_outgoing_amount_ratio"
]

print(
    df[ratio_features]
    .describe(percentiles=[0.90, 0.95, 0.99])
    .round(3)
)

print("\nFEATURE CORRELATIONS")
print("=" * 70)

corr = df[
    original_features + advanced_features
].corr()

for col in advanced_features:

    strongest = (
        corr[col]
        .drop(col)
        .abs()
        .sort_values(ascending=False)
        .head(3)
    )

    print(f"\n{col}")

    for other, value in strongest.items():
        print(f"  {other}: {value:.3f}")

print("\nSCENARIO-LEVEL ADVANCED FEATURE MEANS")
print("=" * 70)

print(
    df.groupby("scenario_type")[advanced_features]
    .mean()
    .round(3)
    .to_string()
)

print("\nDIAGNOSTICS COMPLETED")
