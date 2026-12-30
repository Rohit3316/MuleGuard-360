
import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

BASE = Path("data/synthetic/v3_1")

OUTPUT = Path("data/processed/v3_1/temporal")

TRANSACTION_FILE = BASE / "transactions_v3.csv"
ACCOUNT_FILE = BASE / "accounts_v3.csv"
HISTORICAL_FILE = OUTPUT / "historical_features_v3_1.csv"

CUTOFF = pd.Timestamp(
    "2026-11-15 23:59:59",
    tz="UTC"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==================================================
# LOAD DATA
# ==================================================

print("Loading datasets...")

tx = pd.read_csv(TRANSACTION_FILE)
accounts = pd.read_csv(ACCOUNT_FILE)
historical = pd.read_csv(HISTORICAL_FILE)

tx["occurred_at"] = pd.to_datetime(
    tx["occurred_at"],
    utc=True
)

print("Transactions:", len(tx))
print("Accounts:", len(accounts))


# ==================================================
# HISTORICAL TRANSACTIONS ONLY
# ==================================================

tx = tx[
    (tx["occurred_at"] <= CUTOFF) &
    (tx["status"] == "SUCCESS")
].copy()

print("Historical transactions:", len(tx))

assert tx["occurred_at"].max() <= CUTOFF


# ==================================================
# CONVERT TRANSACTIONS INTO ACCOUNT EVENTS
# ==================================================

outgoing = pd.DataFrame({
    "account_ref": tx["sender_account"],
    "counterparty": tx["receiver_account"],
    "amount": tx["amount"],
    "direction": "OUTGOING",
    "occurred_at": tx["occurred_at"]
})

incoming = pd.DataFrame({
    "account_ref": tx["receiver_account"],
    "counterparty": tx["sender_account"],
    "amount": tx["amount"],
    "direction": "INCOMING",
    "occurred_at": tx["occurred_at"]
})

events = pd.concat(
    [incoming, outgoing],
    ignore_index=True
)

events = events.sort_values(
    ["account_ref", "occurred_at"]
).reset_index(drop=True)

print("Account events:", len(events))


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def calculate_features(group):

    group = group.sort_values(
        "occurred_at"
    ).copy()

    amounts = group["amount"].astype(float)

    incoming_events = group[
        group["direction"] == "INCOMING"
    ]

    outgoing_events = group[
        group["direction"] == "OUTGOING"
    ]

    incoming_count = len(incoming_events)
    outgoing_count = len(outgoing_events)

    incoming_amount = incoming_events["amount"].sum()
    outgoing_amount = outgoing_events["amount"].sum()

    total_count = len(group)

    features = {}

    # ----------------------------------------------
    # 1. DIRECTION RATIOS
    # ----------------------------------------------

    features["incoming_outgoing_count_ratio"] = (
        (incoming_count + 1) /
        (outgoing_count + 1)
    )

    features["incoming_outgoing_amount_ratio"] = (
        (incoming_amount + 1) /
        (outgoing_amount + 1)
    )

    # ----------------------------------------------
    # 2. AMOUNT DISTRIBUTION
    # ----------------------------------------------

    features["transaction_amount_std"] = (
        amounts.std(ddof=0)
        if total_count > 0 else 0
    )

    features["transaction_amount_median"] = (
        amounts.median()
        if total_count > 0 else 0
    )

    mean_amount = amounts.mean()

    features["transaction_amount_cv"] = (
        amounts.std(ddof=0) / mean_amount
        if mean_amount > 0 else 0
    )

    # ----------------------------------------------
    # 3. COUNTERPARTY CONCENTRATION
    # ----------------------------------------------

    counterparty_amounts = (
        group.groupby("counterparty")["amount"]
        .sum()
    )

    total_counterparty_amount = (
        counterparty_amounts.sum()
    )

    if total_counterparty_amount > 0:

        shares = (
            counterparty_amounts /
            total_counterparty_amount
        )

        features["counterparty_hhi"] = (
            shares.pow(2).sum()
        )

        features["top_counterparty_amount_share"] = (
            shares.max()
        )

    else:

        features["counterparty_hhi"] = 0
        features["top_counterparty_amount_share"] = 0

    # ----------------------------------------------
    # 4. TRANSACTION BURSTS
    # ----------------------------------------------

    time_series = pd.Series(
        1,
        index=pd.DatetimeIndex(group["occurred_at"])
    )

    features["max_transactions_1h"] = (
        time_series
        .rolling("1h")
        .sum()
        .max()
    )

    features["max_transactions_6h"] = (
        time_series
        .rolling("6h")
        .sum()
        .max()
    )

    # ----------------------------------------------
    # 5. INTERARRIVAL TIME
    # ----------------------------------------------

    time_differences = (
        group["occurred_at"]
        .diff()
        .dt.total_seconds()
        .dropna() / 60
    )

    features["interarrival_mean_minutes"] = (
        time_differences.mean()
        if len(time_differences) > 0 else 0
    )

    features["interarrival_std_minutes"] = (
        time_differences.std(ddof=0)
        if len(time_differences) > 0 else 0
    )

    # ----------------------------------------------
    # 6. TRANSACTION TIMING
    # ----------------------------------------------

    hours = group["occurred_at"].dt.hour

    off_hours = (
        (hours >= 22) |
        (hours < 6)
    )

    features["off_hours_transaction_ratio"] = (
        off_hours.mean()
    )

    weekend = (
        group["occurred_at"].dt.dayofweek >= 5
    )

    features["weekend_transaction_ratio"] = (
        weekend.mean()
    )

    # ----------------------------------------------
    # 7. DIRECTION SWITCHING
    # ----------------------------------------------

    directions = group["direction"].tolist()

    if len(directions) > 1:

        switches = sum(
            directions[i] != directions[i - 1]
            for i in range(1, len(directions))
        )

        features["direction_switch_ratio"] = (
            switches / (len(directions) - 1)
        )

    else:

        features["direction_switch_ratio"] = 0

    return pd.Series(features)


# ==================================================
# CALCULATE ACCOUNT FEATURES
# ==================================================

print("\nCalculating advanced features...")

advanced = (
    events.groupby("account_ref")
    .apply(calculate_features)
    .reset_index()
)

# Preserve accounts without historical events.

advanced = accounts[["account_ref"]].merge(
    advanced,
    on="account_ref",
    how="left"
)

feature_columns = [
    col for col in advanced.columns
    if col != "account_ref"
]

advanced[feature_columns] = (
    advanced[feature_columns].fillna(0)
)


# ==================================================
# VALIDATION
# ==================================================

print("\nADVANCED FEATURE VALIDATION")
print("=" * 60)

print("Accounts:", len(advanced))
print("Features:", len(feature_columns))
print("Missing values:", advanced.isnull().sum().sum())
print(
    "Duplicate account IDs:",
    advanced["account_ref"].duplicated().sum()
)

assert len(advanced) == len(accounts)
assert advanced["account_ref"].is_unique
assert advanced.isnull().sum().sum() == 0

assert np.isfinite(
    advanced[feature_columns].to_numpy()
).all()


# ==================================================
# SAVE ADVANCED FEATURES
# ==================================================

advanced_path = (
    OUTPUT / "advanced_features_v3_1.csv"
)

advanced.to_csv(
    advanced_path,
    index=False
)


# ==================================================
# COMBINE WITH ORIGINAL HISTORICAL FEATURES
# ==================================================

combined = historical.merge(
    advanced,
    on="account_ref",
    how="inner",
    validate="one_to_one"
)

assert len(combined) == len(historical)

combined_path = (
    OUTPUT / "historical_features_extended_v3_1.csv"
)

combined.to_csv(
    combined_path,
    index=False
)


# ==================================================
# FINAL REPORT
# ==================================================

print("\nFEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("Original features:", len(historical.columns) - 1)
print("Advanced features:", len(feature_columns))
print("Combined features:", len(combined.columns) - 1)

print("\nAdvanced feature preview:")
print(advanced.head().to_string(index=False))

print("\nFeature summary:")
print(
    advanced[feature_columns]
    .describe()
    .round(3)
    .to_string()
)

print("\nSaved:")
print(advanced_path)
print(combined_path)
