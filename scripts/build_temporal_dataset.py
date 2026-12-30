
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TRANSACTIONS_FILE = (
    BASE_DIR / "data/synthetic/v2/transactions_v2.csv"
)

LABELS_FILE = (
    BASE_DIR / "data/synthetic/v2/account_labels_v2.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "data/processed/v2/temporal"
)

CUTOFF = pd.Timestamp(
    "2026-11-06 23:59:59",
    tz="UTC"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

transactions = pd.read_csv(TRANSACTIONS_FILE)
labels = pd.read_csv(LABELS_FILE)

transactions["occurred_at"] = pd.to_datetime(
    transactions["occurred_at"],
    utc=True
)

transactions["amount"] = pd.to_numeric(
    transactions["amount"],
    errors="coerce"
)

print("Transactions loaded:", len(transactions))
print("Account labels loaded:", len(labels))


# --------------------------------------------------
# CREATE ACCOUNT-LEVEL EVENTS
# --------------------------------------------------

sender_events = transactions[
    [
        "transaction_id",
        "sender_account",
        "receiver_account",
        "amount",
        "occurred_at"
    ]
].copy()

sender_events = sender_events.rename(
    columns={"sender_account": "account_ref"}
)

sender_events["direction"] = "OUTGOING"

sender_events["counterparty"] = (
    sender_events["receiver_account"]
)


receiver_events = transactions[
    [
        "transaction_id",
        "sender_account",
        "receiver_account",
        "amount",
        "occurred_at"
    ]
].copy()

receiver_events = receiver_events.rename(
    columns={"receiver_account": "account_ref"}
)

receiver_events["direction"] = "INCOMING"

receiver_events["counterparty"] = (
    receiver_events["sender_account"]
)


events = pd.concat(
    [sender_events, receiver_events],
    ignore_index=True
)

events = events.drop_duplicates(
    subset=["transaction_id", "account_ref"]
)

# Keep historical events only.
historical_events = events[
    events["occurred_at"] <= CUTOFF
].copy()

print(
    "Historical account events:",
    len(historical_events)
)


# --------------------------------------------------
# HISTORICAL FEATURE ENGINEERING
# --------------------------------------------------

features = []

for account, group in historical_events.groupby("account_ref"):

    group = group.sort_values("occurred_at")

    incoming = group[
        group["direction"] == "INCOMING"
    ]

    outgoing = group[
        group["direction"] == "OUTGOING"
    ]

    total_incoming = incoming["amount"].sum()
    total_outgoing = outgoing["amount"].sum()

    # Maximum transaction count in any rolling 24-hour
    # interval, using only historical transactions.
    timestamps = group["occurred_at"].tolist()

    max_transactions_24h = 0
    left = 0

    for right in range(len(timestamps)):

        while (
            timestamps[right] - timestamps[left]
        ).total_seconds() > 86400:

            left += 1

        max_transactions_24h = max(
            max_transactions_24h,
            right - left + 1
        )

    last_transaction = group["occurred_at"].max()
    first_transaction = group["occurred_at"].min()

    inactivity_hours = (
        CUTOFF - last_transaction
    ).total_seconds() / 3600

    features.append({

        "account_ref": account,

        "total_transactions": len(group),

        "incoming_count": len(incoming),

        "outgoing_count": len(outgoing),

        "total_incoming_amount": total_incoming,

        "total_outgoing_amount": total_outgoing,

        "unique_counterparties": (
            group["counterparty"].nunique()
        ),

        "average_transaction_amount": (
            group["amount"].mean()
        ),

        "max_transactions_24h": (
            max_transactions_24h
        ),

        "net_flow": (
            total_incoming - total_outgoing
        ),

        "inactivity_hours_at_cutoff": (
            inactivity_hours
        ),

        "historical_activity_days": (
            (last_transaction - first_transaction)
            .total_seconds() / 86400
        )
    })


historical_features = pd.DataFrame(features)


# --------------------------------------------------
# CREATE FUTURE OUTCOME DATASET SEPARATELY
# --------------------------------------------------

future_events = events[
    events["occurred_at"] > CUTOFF
].copy()

future_counts = (
    future_events.groupby("account_ref")
    ["transaction_id"]
    .nunique()
    .reset_index(name="future_transaction_count")
)

# Only normal and dormant-reactivation accounts
# are included in this initial experiment.
eligible_labels = labels[
    labels["scenario_type"].isin(
        ["NORMAL", "DORMANT_REACTIVATION"]
    )
].copy()

eligible_labels["target"] = (
    eligible_labels["scenario_type"]
    .eq("DORMANT_REACTIVATION")
    .astype(int)
)

future_outcomes = eligible_labels[
    ["account_ref", "scenario_type", "target"]
].merge(
    future_counts,
    on="account_ref",
    how="left"
)

future_outcomes["future_transaction_count"] = (
    future_outcomes["future_transaction_count"]
    .fillna(0)
    .astype(int)
)

future_outcomes["future_activity"] = (
    future_outcomes["future_transaction_count"] > 0
).astype(int)


# --------------------------------------------------
# BUILD TEMPORAL ML DATASET
# --------------------------------------------------

temporal_dataset = historical_features.merge(
    future_outcomes[
        ["account_ref", "target"]
    ],
    on="account_ref",
    how="inner"
)

# Account IDs and scenario descriptions are not predictors.
# target is the supervised learning outcome.
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

historical_features.to_csv(
    OUTPUT_DIR / "historical_account_features.csv",
    index=False
)

future_outcomes.to_csv(
    OUTPUT_DIR / "future_outcomes.csv",
    index=False
)

temporal_dataset.to_csv(
    OUTPUT_DIR / "temporal_ml_dataset.csv",
    index=False
)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nTEMPORAL DATASET CREATED")
print("=" * 60)

print("Historical feature shape:", historical_features.shape)
print("Future outcome shape:", future_outcomes.shape)
print("Temporal ML shape:", temporal_dataset.shape)

print("\nTARGET DISTRIBUTION")
print(temporal_dataset["target"].value_counts().to_string())

print("\nSCENARIO DISTRIBUTION")
print(
    future_outcomes["scenario_type"]
    .value_counts()
    .to_string()
)

print("\nMISSING VALUES")
print(temporal_dataset.isnull().sum().to_string())

print("\nFUTURE ACTIVITY CHECK")
print(
    future_outcomes.groupby(
        ["scenario_type", "future_activity"]
    ).size().to_string()
)

print("\nOUTPUT FILES")
print(
    OUTPUT_DIR / "historical_account_features.csv"
)
print(
    OUTPUT_DIR / "future_outcomes.csv"
)
print(
    OUTPUT_DIR / "temporal_ml_dataset.csv"
)

print("\nSUCCESS")
