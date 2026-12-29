from pathlib import Path

import pandas as pd


# -------------------------------------------------------
# 1. Project paths
# -------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRANSACTION_FILE = ROOT / "data/synthetic/synthetic_transactions.csv"
LABEL_FILE = ROOT / "data/synthetic/account_labels.csv"

GRAPH_FILE = (
    ROOT / "data/processed/graph/account_graph_metrics.csv"
)

TEMPORAL_FILE = (
    ROOT / "data/processed/pass_through/account_pass_through_features.csv"
)

OUTPUT_DIR = ROOT / "data/processed/ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "mule_account_ml_dataset.csv"


# -------------------------------------------------------
# 2. Load source data
# -------------------------------------------------------

transactions = pd.read_csv(TRANSACTION_FILE)
labels = pd.read_csv(LABEL_FILE)
graph = pd.read_csv(GRAPH_FILE)
temporal = pd.read_csv(TEMPORAL_FILE)

print("Input datasets loaded")
print("Transactions:", len(transactions))
print("Labels:", len(labels))
print("Graph accounts:", len(graph))
print("Temporal accounts:", len(temporal))


# -------------------------------------------------------
# 3. Validate source data
# -------------------------------------------------------

required_transaction_columns = [
    "external_transaction_ref",
    "sender_account_ref",
    "receiver_account_ref",
    "amount",
    "occurred_at",
]

for column in required_transaction_columns:
    if column not in transactions.columns:
        raise ValueError(f"Missing transaction column: {column}")

if transactions["external_transaction_ref"].duplicated().any():
    raise ValueError("Duplicate transaction IDs found.")

transactions["amount"] = pd.to_numeric(
    transactions["amount"], errors="raise"
)

transactions["occurred_at"] = pd.to_datetime(
    transactions["occurred_at"], utc=True, errors="raise"
)

if transactions["amount"].isna().any() or (
    transactions["amount"] <= 0
).any():
    raise ValueError("Invalid transaction amounts found.")

if transactions[
    ["sender_account_ref", "receiver_account_ref", "occurred_at"]
].isnull().any().any():
    raise ValueError("Missing required transaction values.")


# -------------------------------------------------------
# 4. Calculate transaction features
# -------------------------------------------------------

# Incoming account perspective
incoming = transactions.rename(
    columns={
        "receiver_account_ref": "account_ref",
        "sender_account_ref": "counterparty_ref",
    }
).copy()

incoming["direction"] = "IN"

# Outgoing account perspective
outgoing = transactions.rename(
    columns={
        "sender_account_ref": "account_ref",
        "receiver_account_ref": "counterparty_ref",
    }
).copy()

outgoing["direction"] = "OUT"

events = pd.concat(
    [incoming, outgoing],
    ignore_index=True,
)

transaction_features = (
    events.groupby("account_ref")
    .agg(
        total_transaction_events=(
            "external_transaction_ref", "count"
        ),
        average_transaction_amount=("amount", "mean"),
        max_transaction_amount=("amount", "max"),
        unique_counterparty_count=("counterparty_ref", "nunique"),
    )
    .reset_index()
)

incoming_features = (
    incoming.groupby("account_ref")
    .agg(
        incoming_transaction_count=(
            "external_transaction_ref", "count"
        ),
        total_incoming_amount=("amount", "sum"),
    )
    .reset_index()
)

outgoing_features = (
    outgoing.groupby("account_ref")
    .agg(
        outgoing_transaction_count=(
            "external_transaction_ref", "count"
        ),
        total_outgoing_amount=("amount", "sum"),
    )
    .reset_index()
)

transaction_features = transaction_features.merge(
    incoming_features,
    on="account_ref",
    how="left",
)

transaction_features = transaction_features.merge(
    outgoing_features,
    on="account_ref",
    how="left",
)

transaction_features[
    ["incoming_transaction_count", "total_incoming_amount",
     "outgoing_transaction_count", "total_outgoing_amount"]
] = transaction_features[
    ["incoming_transaction_count", "total_incoming_amount",
     "outgoing_transaction_count", "total_outgoing_amount"]
].fillna(0)

transaction_features["net_flow"] = (
    transaction_features["total_incoming_amount"]
    - transaction_features["total_outgoing_amount"]
)


# -------------------------------------------------------
# 5. Select graph features
# -------------------------------------------------------

graph_columns = [
    "account_ref",
    "in_degree",
    "out_degree",
    "pagerank",
    "betweenness_centrality",
    "connected_component",
    "many_incoming_flag",
    "many_outgoing_flag",
]

missing_graph_columns = set(graph_columns) - set(graph.columns)

if missing_graph_columns:
    raise ValueError(
        f"Missing graph columns: {missing_graph_columns}"
    )

graph_features = graph[graph_columns].copy()


# -------------------------------------------------------
# 6. Select time-aware features
# -------------------------------------------------------

temporal_columns = [
    "account_ref",
    "matched_outgoing_amount",
    "fast_matched_amount",
    "matched_pair_count",
    "fast_pair_count",
    "pass_through_ratio",
    "fast_pass_through_ratio",
    "average_holding_minutes",
    "many_incoming_flag",
    "many_outgoing_flag",
    "high_pass_through_flag",
    "rapid_pass_through_flag",
    "risk_score",
]

missing_temporal_columns = set(temporal_columns) - set(
    temporal.columns
)

if missing_temporal_columns:
    raise ValueError(
        f"Missing temporal columns: {missing_temporal_columns}"
    )

temporal_features = temporal[temporal_columns].copy()

# Rename overlapping flags to distinguish their sources.
temporal_features = temporal_features.rename(
    columns={
        "many_incoming_flag": "temporal_many_incoming_flag",
        "many_outgoing_flag": "temporal_many_outgoing_flag",
    }
)


# -------------------------------------------------------
# 7. Merge all feature groups
# -------------------------------------------------------

dataset = transaction_features.merge(
    graph_features,
    on="account_ref",
    how="outer",
    validate="one_to_one",
)

dataset = dataset.merge(
    temporal_features,
    on="account_ref",
    how="outer",
    validate="one_to_one",
)

dataset = dataset.merge(
    labels[["account_ref", "synthetic_label"]],
    on="account_ref",
    how="left",
    validate="one_to_one",
)

if dataset["synthetic_label"].isna().any():
    raise ValueError("Some accounts are missing target labels.")

dataset["synthetic_label"] = dataset["synthetic_label"].astype(int)


# -------------------------------------------------------
# 8. Handle missing feature values
# -------------------------------------------------------

feature_columns = [
    column for column in dataset.columns
    if column not in ["account_ref", "synthetic_label"]
]

for column in feature_columns:
    dataset[column] = pd.to_numeric(
        dataset[column], errors="coerce"
    )

dataset[feature_columns] = dataset[feature_columns].fillna(0)


# -------------------------------------------------------
# 9. Remove non-predictive and leakage-prone columns
# -------------------------------------------------------

# connected_component is an identifier, not a behavioral
# feature. The synthetic target is kept separately.
dataset = dataset.drop(
    columns=["connected_component"],
    errors="ignore",
)

# Account references are identifiers, not model inputs.
# Keep them for investigation and traceability.

dataset = dataset.sort_values("account_ref").reset_index(drop=True)


# -------------------------------------------------------
# 10. Validate the final ML dataset
# -------------------------------------------------------

if dataset["account_ref"].duplicated().any():
    raise ValueError("Duplicate account rows found.")

if dataset.isnull().any().any():
    raise ValueError("Null values remain in the ML dataset.")

if not set(dataset["synthetic_label"].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if len(dataset) != len(labels):
    raise ValueError(
        "Dataset account count does not match label account count."
    )


# -------------------------------------------------------
# 11. Export the ML dataset
# -------------------------------------------------------

dataset.to_csv(OUTPUT_FILE, index=False)

print("\nML DATASET CREATED")
print("------------------")
print("Rows:", len(dataset))
print("Columns:", len(dataset.columns))
# print("Feature count:", len(feature_columns) - 1)
print(
    "Feature count:",
    len([
        c for c in dataset.columns
        if c not in ["account_ref", "synthetic_label"]
    ])
)
print("Output:", OUTPUT_FILE)

print("\nTarget distribution:")
print(dataset["synthetic_label"].value_counts().sort_index())

print("\nDataset preview:")
print(dataset.to_string(index=False))

print("\nDay 9 dataset building completed successfully!")
