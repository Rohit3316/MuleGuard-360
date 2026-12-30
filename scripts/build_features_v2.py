
from collections import deque
from pathlib import Path

import networkx as nx
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path("data/synthetic/v2")
OUTPUT_DIR = Path("data/processed/v2")

TRANSACTION_FILE = INPUT_DIR / "transactions_v2.csv"
ACCOUNT_FILE = INPUT_DIR / "accounts_v2.csv"
LABEL_FILE = INPUT_DIR / "account_labels_v2.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "graph").mkdir(exist_ok=True)
(OUTPUT_DIR / "temporal").mkdir(exist_ok=True)

MATCHING_WINDOW_SECONDS = 24 * 60 * 60
RAPID_TRANSFER_SECONDS = 60 * 60


# ============================================================
# STEP 1: LOAD DATA
# ============================================================

print("\nDAY 11 - LARGE SCALE FEATURE ENGINEERING")
print("========================================")

transactions_pd = pd.read_csv(TRANSACTION_FILE)
accounts_pd = pd.read_csv(ACCOUNT_FILE)
labels_pd = pd.read_csv(LABEL_FILE)

transactions_pd["occurred_at"] = pd.to_datetime(
    transactions_pd["occurred_at"],
    utc=True
)

print("\nInput data loaded")
print("Transactions:", len(transactions_pd))
print("Accounts:", len(accounts_pd))
print("Labels:", len(labels_pd))

required_columns = {
    "transaction_id",
    "sender_account",
    "receiver_account",
    "amount",
    "occurred_at"
}

missing_columns = required_columns - set(transactions_pd.columns)

if missing_columns:
    raise ValueError(
        f"Missing transaction columns: {missing_columns}"
    )

if transactions_pd["transaction_id"].duplicated().any():
    raise ValueError("Duplicate transaction IDs found.")

if (transactions_pd["amount"] <= 0).any():
    raise ValueError("Non-positive transaction amount found.")


# ============================================================
# STEP 2: PYSPARK TRANSACTION AGGREGATIONS
# ============================================================

spark = (
    SparkSession.builder
    .appName("MuleGuard360-Day11")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    transactions_spark = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(TRANSACTION_FILE))
    )

    transactions_spark = transactions_spark.withColumn(
        "occurred_at",
        F.to_timestamp("occurred_at")
    )

    # Outgoing transaction features
    outgoing = (
        transactions_spark
        .groupBy("sender_account")
        .agg(
            F.count("*").alias("outgoing_transaction_count"),
            F.sum("amount").alias("total_outgoing_amount"),
            F.avg("amount").alias("average_outgoing_amount"),
            F.max("amount").alias("max_outgoing_amount"),
            F.countDistinct("receiver_account").alias(
                "unique_outgoing_counterparties"
            )
        )
        .withColumnRenamed("sender_account", "account_ref")
    )

    # Incoming transaction features
    incoming = (
        transactions_spark
        .groupBy("receiver_account")
        .agg(
            F.count("*").alias("incoming_transaction_count"),
            F.sum("amount").alias("total_incoming_amount"),
            F.avg("amount").alias("average_incoming_amount"),
            F.max("amount").alias("max_incoming_amount"),
            F.countDistinct("sender_account").alias(
                "unique_incoming_counterparties"
            )
        )
        .withColumnRenamed("receiver_account", "account_ref")
    )

    # Include every account, even if it only sends or receives.
    all_account_refs = (
        accounts_pd[["account_ref"]]
        .drop_duplicates()
    )

    account_base = spark.createDataFrame(all_account_refs)

    transaction_features = (
        account_base
        .join(incoming, on="account_ref", how="left")
        .join(outgoing, on="account_ref", how="left")
    )

    numeric_columns = [
        "incoming_transaction_count",
        "total_incoming_amount",
        "average_incoming_amount",
        "max_incoming_amount",
        "unique_incoming_counterparties",
        "outgoing_transaction_count",
        "total_outgoing_amount",
        "average_outgoing_amount",
        "max_outgoing_amount",
        "unique_outgoing_counterparties"
    ]

    for column in numeric_columns:
        transaction_features = transaction_features.withColumn(
            column,
            F.coalesce(F.col(column), F.lit(0))
        )

    transaction_features = (
        transaction_features
        .withColumn(
            "total_transaction_events",
            F.col("incoming_transaction_count")
            + F.col("outgoing_transaction_count")
        )
        .withColumn(
            "net_flow",
            F.col("total_incoming_amount")
            - F.col("total_outgoing_amount")
        )
        .withColumn(
            "unique_counterparty_count",
            F.col("unique_incoming_counterparties")
            + F.col("unique_outgoing_counterparties")
        )
    )

    # This is a sum of the two directional distinct counts.
    # The same counterparty can appear in both directions.
    # Correct the unique count using actual counterparties below.

    spark_transaction_features = transaction_features.toPandas()

finally:
    spark.stop()


print("\nPySpark aggregation completed")


# ============================================================
# STEP 3: EXACT COUNTERPARTY COUNTS AND VELOCITY FEATURES
# ============================================================

counterparties = {}

events_by_account = {}

for row in transactions_pd.itertuples(index=False):

    sender = row.sender_account
    receiver = row.receiver_account
    timestamp = row.occurred_at

    counterparties.setdefault(sender, set()).add(receiver)
    counterparties.setdefault(receiver, set()).add(sender)

    events_by_account.setdefault(sender, []).append(timestamp)
    events_by_account.setdefault(receiver, []).append(timestamp)


spark_transaction_features["unique_counterparty_count"] = (
    spark_transaction_features["account_ref"]
    .map(lambda x: len(counterparties.get(x, set())))
    .fillna(0)
    .astype(int)
)


def calculate_max_events(timestamps, window_seconds):
    """Return the maximum number of events in a sliding time window."""

    timestamps = sorted(timestamps)

    left = 0
    maximum = 0

    for right in range(len(timestamps)):
        while (
            timestamps[right] - timestamps[left]
        ).total_seconds() > window_seconds:
            left += 1

        maximum = max(maximum, right - left + 1)

    return maximum


spark_transaction_features["max_transactions_1h"] = (
    spark_transaction_features["account_ref"]
    .map(
        lambda x: calculate_max_events(
            events_by_account.get(x, []),
            60 * 60
        )
    )
)

spark_transaction_features["max_transactions_24h"] = (
    spark_transaction_features["account_ref"]
    .map(
        lambda x: calculate_max_events(
            events_by_account.get(x, []),
            24 * 60 * 60
        )
    )
)


# ============================================================
# STEP 4: NETWORKX GRAPH FEATURES
# ============================================================

graph = nx.DiGraph()

graph.add_nodes_from(accounts_pd["account_ref"].tolist())

edge_data = (
    transactions_pd
    .groupby(
        ["sender_account", "receiver_account"],
        as_index=False
    )
    .agg(
        transaction_count=("transaction_id", "count"),
        total_amount=("amount", "sum")
    )
)

for row in edge_data.itertuples(index=False):
    graph.add_edge(
        row.sender_account,
        row.receiver_account,
        transaction_count=row.transaction_count,
        total_amount=row.total_amount
    )

pagerank = nx.pagerank(graph, weight="total_amount")

betweenness = nx.betweenness_centrality(
    graph,
    normalized=True,
    weight=None
)

component_map = {}

for component_id, component in enumerate(
    nx.weakly_connected_components(graph),
    start=1
):
    for account in component:
        component_map[account] = component_id


graph_rows = []

for account in graph.nodes():

    graph_rows.append({
        "account_ref": account,
        "in_degree": graph.in_degree(account),
        "out_degree": graph.out_degree(account),
        "pagerank": pagerank.get(account, 0.0),
        "betweenness_centrality": betweenness.get(account, 0.0),
        "connected_component": component_map.get(account, 0)
    })


graph_features = pd.DataFrame(graph_rows)

graph_features.to_csv(
    OUTPUT_DIR / "graph" / "graph_features_v2.csv",
    index=False
)

print("NetworkX graph analysis completed")
print("Graph nodes:", graph.number_of_nodes())
print("Graph edges:", graph.number_of_edges())


# ============================================================
# STEP 5: TIME-AWARE FIFO PASS-THROUGH MATCHING
# ============================================================

incoming_events = transactions_pd[
    [
        "receiver_account",
        "amount",
        "occurred_at"
    ]
].rename(
    columns={"receiver_account": "account_ref"}
).copy()

incoming_events["direction"] = "IN"
incoming_events["priority"] = 1

outgoing_events = transactions_pd[
    [
        "sender_account",
        "amount",
        "occurred_at"
    ]
].rename(
    columns={"sender_account": "account_ref"}
).copy()

outgoing_events["direction"] = "OUT"
outgoing_events["priority"] = 0

account_events = pd.concat(
    [incoming_events, outgoing_events],
    ignore_index=True
)

account_events = account_events.sort_values(
    ["account_ref", "occurred_at", "priority"]
)

temporal_rows = []

for account_ref, group in account_events.groupby("account_ref"):

    # Each queue entry contains:
    # [incoming timestamp, remaining incoming amount]
    incoming_queue = deque()

    matched_outgoing_amount = 0.0
    fast_matched_amount = 0.0

    matched_pair_count = 0
    fast_pair_count = 0

    holding_times = []

    for event in group.itertuples(index=False):

        current_time = event.occurred_at
        amount = float(event.amount)

        if event.direction == "IN":

            incoming_queue.append([
                current_time,
                amount
            ])

        else:

            remaining_outgoing = amount

            # Remove expired incoming amounts.
            while incoming_queue:

                oldest_time, oldest_remaining = incoming_queue[0]

                age_seconds = (
                    current_time - oldest_time
                ).total_seconds()

                if age_seconds > MATCHING_WINDOW_SECONDS:
                    incoming_queue.popleft()
                else:
                    break

            # Match outgoing funds against earlier incoming funds.
            while remaining_outgoing > 0.000001 and incoming_queue:

                incoming_time, available_amount = incoming_queue[0]

                age_seconds = (
                    current_time - incoming_time
                ).total_seconds()

                if age_seconds < 0:
                    break

                matched_amount = min(
                    remaining_outgoing,
                    available_amount
                )

                matched_outgoing_amount += matched_amount
                matched_pair_count += 1

                holding_minutes = age_seconds / 60
                holding_times.append(holding_minutes)

                if age_seconds <= RAPID_TRANSFER_SECONDS:
                    fast_matched_amount += matched_amount
                    fast_pair_count += 1

                remaining_outgoing -= matched_amount
                available_amount -= matched_amount

                if available_amount <= 0.000001:
                    incoming_queue.popleft()
                else:
                    incoming_queue[0][1] = available_amount

    account_incoming_total = float(
        transactions_pd.loc[
            transactions_pd["receiver_account"] == account_ref,
            "amount"
        ].sum()
    )

    pass_through_ratio = (
        matched_outgoing_amount / account_incoming_total
        if account_incoming_total > 0
        else 0.0
    )

    fast_pass_through_ratio = (
        fast_matched_amount / account_incoming_total
        if account_incoming_total > 0
        else 0.0
    )

    temporal_rows.append({
        "account_ref": account_ref,
        "matched_outgoing_amount": matched_outgoing_amount,
        "fast_matched_amount": fast_matched_amount,
        "matched_pair_count": matched_pair_count,
        "fast_pair_count": fast_pair_count,
        "pass_through_ratio": pass_through_ratio,
        "fast_pass_through_ratio": fast_pass_through_ratio,
        "average_holding_minutes": (
            sum(holding_times) / len(holding_times)
            if holding_times else 0.0
        )
    })


temporal_features = pd.DataFrame(temporal_rows)

temporal_features.to_csv(
    OUTPUT_DIR / "temporal" / "temporal_features_v2.csv",
    index=False
)

print("FIFO temporal matching completed")


# ============================================================
# STEP 6: COMBINE ALL FEATURES
# ============================================================

dataset = spark_transaction_features.merge(
    graph_features,
    on="account_ref",
    how="left",
    validate="one_to_one"
)

dataset = dataset.merge(
    temporal_features,
    on="account_ref",
    how="left",
    validate="one_to_one"
)

dataset = dataset.merge(
    labels_pd[["account_ref", "synthetic_label"]],
    on="account_ref",
    how="left",
    validate="one_to_one"
)


# ============================================================
# STEP 7: FLAGS AND HEURISTIC RISK SCORE
# ============================================================

dataset["many_incoming_flag"] = (
    dataset["incoming_transaction_count"] >= 5
).astype(int)

dataset["many_outgoing_flag"] = (
    dataset["outgoing_transaction_count"] >= 5
).astype(int)

dataset["high_pass_through_flag"] = (
    dataset["pass_through_ratio"] >= 0.70
).astype(int)

dataset["rapid_pass_through_flag"] = (
    dataset["fast_pass_through_ratio"] >= 0.50
).astype(int)

dataset["risk_score"] = (
    dataset["many_incoming_flag"] * 20
    + dataset["many_outgoing_flag"] * 15
    + dataset["high_pass_through_flag"] * 20
    + dataset["rapid_pass_through_flag"] * 30
)

dataset["risk_score"] = dataset["risk_score"].clip(0, 85)


# ============================================================
# STEP 8: FINAL VALIDATION
# ============================================================

if dataset["account_ref"].duplicated().any():
    raise ValueError("Duplicate account rows found.")

if dataset["synthetic_label"].isna().any():
    raise ValueError("Missing synthetic labels found.")

if dataset.isnull().any().any():
    raise ValueError("Missing feature values found.")

if not set(dataset["synthetic_label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels found.")

feature_columns = [
    column for column in dataset.columns
    if column not in ["account_ref", "synthetic_label"]
]

if dataset[feature_columns].select_dtypes(
    include="object"
).shape[1] > 0:
    raise ValueError("Unexpected non-numeric feature columns found.")


# ============================================================
# STEP 9: SAVE OUTPUT
# ============================================================

output_file = OUTPUT_DIR / "mule_account_ml_dataset_v2.csv"

dataset.to_csv(output_file, index=False)

print("\nDAY 11 FEATURE ENGINEERING COMPLETED")
print("------------------------------------")

print("Accounts:", len(dataset))
print("Columns:", len(dataset.columns))
print("Features:", len(feature_columns))

print("\nTarget distribution:")
print(dataset["synthetic_label"].value_counts())

print("\nFeature dataset preview:")
print(dataset.head(10).to_string(index=False))

print("\nOutput:")
print(output_file)
