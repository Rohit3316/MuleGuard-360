import numpy as np
import pandas as pd
from pathlib import Path

INPUT = Path(
    "data/processed/v3_1/temporal/"
    "historical_features_extended_v3_1.csv"
)

OUTPUT = Path(
    "data/processed/v3_1/temporal/"
    "historical_features_model_v3_1.csv"
)

df = pd.read_csv(INPUT)

required = [
    "account_ref",
    "total_incoming_amount",
    "total_outgoing_amount",
    "outgoing_count",
    "incoming_outgoing_amount_ratio",
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df["account_ref"].duplicated().any():
    raise ValueError("Duplicate account_ref values found.")

if df[required[1:]].isna().any().any():
    raise ValueError("Missing values found in required columns.")

if (df["incoming_outgoing_amount_ratio"] < 0).any():
    raise ValueError("Negative amount ratio found.")

# Feature 1: Reduce extreme ratio scale.
df["log_incoming_outgoing_amount_ratio"] = np.log1p(
    df["incoming_outgoing_amount_ratio"]
)

# Feature 2: Explicitly identify accounts with no outgoing activity.
df["no_outgoing_activity_flag"] = (
    df["outgoing_count"] == 0
).astype(int)

# Validate consistency.
zero_outgoing = df["outgoing_count"] == 0

if not (
    df.loc[zero_outgoing, "total_outgoing_amount"] == 0
).all():
    raise ValueError(
        "Zero outgoing count does not match outgoing amount."
    )

if not (
    df.loc[~zero_outgoing, "total_outgoing_amount"] > 0
).all():
    raise ValueError(
        "Positive outgoing count has non-positive outgoing amount."
    )

# Save model-ready historical features.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nRATIO FEATURE ENGINEERING COMPLETED")
print("=" * 65)

print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(
    "New predictors: "
    "log_incoming_outgoing_amount_ratio, "
    "no_outgoing_activity_flag"
)

print("\nLOG RATIO DISTRIBUTION")
print(
    df["log_incoming_outgoing_amount_ratio"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
)

print("\nNO OUTGOING ACTIVITY")
print(
    df["no_outgoing_activity_flag"].value_counts()
)

print("\nOUTPUT")
print(OUTPUT)
