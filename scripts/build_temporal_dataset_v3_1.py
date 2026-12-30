from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data/synthetic/v3_1"

TRANSACTIONS_FILE = DATA_DIR / "transactions_v3.csv"
LABELS_FILE = DATA_DIR / "account_labels_v3.csv"
ACCOUNTS_FILE = DATA_DIR / "accounts_v3.csv"

OUTPUT_DIR = BASE_DIR / "data/processed/v3_1/temporal"

CUTOFF = pd.Timestamp(
    "2026-11-15 23:59:59",
    tz="UTC"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

transactions = pd.read_csv(TRANSACTIONS_FILE)
labels = pd.read_csv(LABELS_FILE)
accounts = pd.read_csv(ACCOUNTS_FILE)

transactions["occurred_at"] = pd.to_datetime(
    transactions["occurred_at"],
    utc=True
)

transactions["amount"] = pd.to_numeric(
    transactions["amount"],
    errors="coerce"
)

print("V3.1 TEMPORAL FEATURE ENGINEERING")
print("=" * 65)

print("Transactions loaded:", len(transactions))
print("Labels loaded:", len(labels))
print("Accounts loaded:", len(accounts))
print("Observation cutoff:", CUTOFF)


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

assert accounts["account_ref"].is_unique, (
    "Duplicate account_ref found in accounts file"
)

assert labels["account_ref"].is_unique, (
    "Duplicate account_ref found in labels file"
)

assert transactions["transaction_id"].is_unique, (
    "Duplicate transaction_id found"
)

assert set(labels["account_ref"]) == set(accounts["account_ref"]), (
    "Account IDs in labels and accounts do not match"
)

assert transactions["occurred_at"].notna().all(), (
    "Missing or invalid transaction timestamps found"
)

assert transactions["amount"].notna().all(), (
    "Missing or invalid transaction amounts found"
)

assert (transactions["amount"] > 0).all(), (
    "Non-positive transaction amounts found"
)

known_accounts = set(accounts["account_ref"])

unknown_senders = (
    set(transactions["sender_account"]) - known_accounts
)

unknown_receivers = (
    set(transactions["receiver_account"]) - known_accounts
)

assert not unknown_senders, "Unknown sender accounts found"
assert not unknown_receivers, "Unknown receiver accounts found"

assert set(labels["synthetic_label"].unique()).issubset({0, 1}), (
    "Unexpected target label values"
)


# --------------------------------------------------
# KEEP SUCCESSFUL TRANSACTIONS ONLY
# --------------------------------------------------

print("\nTRANSACTION STATUS DISTRIBUTION")
print(transactions["status"].value_counts(dropna=False))

successful_transactions = transactions[
    transactions["status"].eq("SUCCESS")
].copy()

print(
    "\nSuccessful transactions:",
    len(successful_transactions)
)

print(
    "Excluded non-successful transactions:",
    len(transactions) - len(successful_transactions)
)


# --------------------------------------------------
# CREATE ACCOUNT-LEVEL EVENTS
# --------------------------------------------------

columns = [
    "transaction_id",
    "sender_account",
    "receiver_account",
    "amount",
    "occurred_at"
]

sender_events = successful_transactions[columns].copy()

sender_events = sender_events.rename(
    columns={"sender_account": "account_ref"}
)

sender_events["direction"] = "OUTGOING"
sender_events["counterparty"] = (
    sender_events["receiver_account"]
)


receiver_events = successful_transactions[columns].copy()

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

print("\nTotal account-level events:", len(events))


# --------------------------------------------------
# SPLIT HISTORICAL AND FUTURE EVENTS
# --------------------------------------------------

historical_events = events[
    events["occurred_at"] <= CUTOFF
].copy()

future_events = events[
    events["occurred_at"] > CUTOFF
].copy()

print("Historical account events:", len(historical_events))
print("Future account events:", len(future_events))


# --------------------------------------------------
# HISTORICAL FEATURE ENGINEERING
# --------------------------------------------------

feature_rows = []

for account_ref, group in historical_events.groupby("account_ref"):

    group = group.sort_values("occurred_at")

    incoming = group[
        group["direction"] == "INCOMING"
    ]

    outgoing = group[
        group["direction"] == "OUTGOING"
    ]

    total_incoming = incoming["amount"].sum()
    total_outgoing = outgoing["amount"].sum()

    timestamps = group["occurred_at"].tolist()

    # Maximum events inside any rolling 24-hour interval.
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

    first_transaction = group["occurred_at"].min()
    last_transaction = group["occurred_at"].max()

    inactivity_hours = (
        CUTOFF - last_transaction
    ).total_seconds() / 3600

    feature_rows.append({

        "account_ref": account_ref,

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


historical_features = pd.DataFrame(feature_rows)


# --------------------------------------------------
# RETAIN ALL ACCOUNTS
# --------------------------------------------------

# Start from the complete account list.
# This prevents accounts with no historical events
# from disappearing from the dataset.

historical_features = accounts[
    ["account_ref"]
].merge(
    historical_features,
    on="account_ref",
    how="left"
)

count_columns = [
    "total_transactions",
    "incoming_count",
    "outgoing_count",
    "unique_counterparties",
    "max_transactions_24h",
    "historical_activity_days"
]

amount_columns = [
    "total_incoming_amount",
    "total_outgoing_amount",
    "average_transaction_amount",
    "net_flow"
]

historical_features[count_columns] = (
    historical_features[count_columns].fillna(0)
)

historical_features[amount_columns] = (
    historical_features[amount_columns].fillna(0)
)

# Inactivity is undefined if an account has no
# historical transaction. Keep it as NaN in that case.


# --------------------------------------------------
# FUTURE OUTCOMES — LABELS AND AUDIT ONLY
# --------------------------------------------------

future_counts = (
    future_events.groupby("account_ref")["transaction_id"]
    .nunique()
    .reset_index(name="future_transaction_count")
)

future_outcomes = labels[
    ["account_ref", "synthetic_label", "scenario_type", "label_source"]
].copy()

future_outcomes = future_outcomes.rename(
    columns={"synthetic_label": "target"}
)

future_outcomes = future_outcomes.merge(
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
# BUILD FINAL TEMPORAL ML DATASET
# --------------------------------------------------

temporal_dataset = historical_features.merge(
    future_outcomes[
        ["account_ref", "target"]
    ],
    on="account_ref",
    how="inner"
)

# Only historical features and the target are included.
# No scenario_type or future transaction count in X.

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

historical_features.to_csv(
    OUTPUT_DIR / "historical_features_v3_1.csv",
    index=False
)

future_outcomes.to_csv(
    OUTPUT_DIR / "future_outcomes_v3_1.csv",
    index=False
)

temporal_dataset.to_csv(
    OUTPUT_DIR / "temporal_ml_dataset_v3_1.csv",
    index=False
)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

feature_columns = [
    column
    for column in temporal_dataset.columns
    if column not in ["account_ref", "target"]
]

assert len(temporal_dataset) == len(accounts), (
    "Some accounts were lost while building the dataset"
)

assert temporal_dataset["account_ref"].is_unique, (
    "Duplicate account rows found"
)

assert set(temporal_dataset["target"].unique()).issubset({0, 1}), (
    "Unexpected target values"
)

assert "scenario_type" not in feature_columns
assert "future_transaction_count" not in feature_columns
assert "future_activity" not in feature_columns

print("\nTEMPORAL V3.1 DATASET CREATED")
print("=" * 65)

print("Historical feature shape:", historical_features.shape)
print("Future outcome shape:", future_outcomes.shape)
print("Temporal ML shape:", temporal_dataset.shape)

print("\nTARGET DISTRIBUTION")
print(temporal_dataset["target"].value_counts().sort_index())

print("\nSCENARIO DISTRIBUTION")
print(future_outcomes["scenario_type"].value_counts())

print("\nFEATURE COLUMNS")
for column in feature_columns:
    print("-", column)

print("\nMISSING VALUES")
print(temporal_dataset.isna().sum())

print("\nFUTURE TRANSACTION COUNT — AUDIT ONLY")
print(
    future_outcomes.groupby("target")[
        "future_transaction_count"
    ].describe().round(2)
)

print("\nOUTPUT FILES")
print(OUTPUT_DIR / "historical_features_v3_1.csv")
print(OUTPUT_DIR / "future_outcomes_v3_1.csv")
print(OUTPUT_DIR / "temporal_ml_dataset_v3_1.csv")

print("\nValidation completed.")
