from pathlib import Path

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# -------------------------------------------------------
# 1. Project paths
# -------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRANSACTION_FILE = (
    PROJECT_ROOT / "data" / "synthetic" / "synthetic_transactions.csv"
)

LABEL_FILE = (
    PROJECT_ROOT / "data" / "synthetic" / "account_labels.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "graph"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------
# 2. Load transaction data
# -------------------------------------------------------

transactions = pd.read_csv(TRANSACTION_FILE)

required_columns = [
    "external_transaction_ref",
    "sender_account_ref",
    "receiver_account_ref",
    "amount",
    "occurred_at",
]

missing_columns = [
    column for column in required_columns
    if column not in transactions.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

transactions["amount"] = pd.to_numeric(
    transactions["amount"], errors="raise"
)

transactions["occurred_at"] = pd.to_datetime(
    transactions["occurred_at"], utc=True, errors="raise"
)

if (transactions["amount"] <= 0).any():
    raise ValueError("Transaction amounts must be positive.")

if transactions[required_columns].isnull().any().any():
    raise ValueError("Required transaction fields contain null values.")

print("Transactions loaded:", len(transactions))


# -------------------------------------------------------
# 3. Create a directed graph
# -------------------------------------------------------

G = nx.DiGraph()

# Add all accounts as nodes.
accounts = set(transactions["sender_account_ref"]) | set(
    transactions["receiver_account_ref"]
)

G.add_nodes_from(accounts)

# Aggregate multiple transactions between the same accounts.
edge_data = (
    transactions.groupby(
        ["sender_account_ref", "receiver_account_ref"],
        as_index=False
    )
    .agg(
        total_amount=("amount", "sum"),
        transaction_count=("external_transaction_ref", "count"),
        first_transaction=("occurred_at", "min"),
        last_transaction=("occurred_at", "max"),
    )
)

for _, row in edge_data.iterrows():
    G.add_edge(
        row["sender_account_ref"],
        row["receiver_account_ref"],
        weight=float(row["total_amount"]),
        transaction_count=int(row["transaction_count"]),
        first_transaction=row["first_transaction"].isoformat(),
        last_transaction=row["last_transaction"].isoformat(),
    )

print("Graph nodes:", G.number_of_nodes())
print("Graph edges:", G.number_of_edges())


# -------------------------------------------------------
# 4. Calculate account-level graph metrics
# -------------------------------------------------------

in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())

in_amount = dict(
    G.in_degree(weight="weight")
)

out_amount = dict(
    G.out_degree(weight="weight")
)

pagerank = nx.pagerank(G, weight="weight")

# Betweenness indicates how often a node lies on
# shortest paths between other nodes.
betweenness = nx.betweenness_centrality(
    G,
    normalized=True,
    weight=None,
)

# Connected components are calculated on an undirected
# view because the directed graph may not be strongly connected.
component_map = {}

for component_id, component in enumerate(
    nx.connected_components(G.to_undirected()),
    start=1,
):
    for account in component:
        component_map[account] = component_id


# -------------------------------------------------------
# 5. Calculate transparent risk indicators
# -------------------------------------------------------

metrics = []

for account in G.nodes():

    incoming = float(in_amount[account])
    outgoing = float(out_amount[account])

    total_flow = incoming + outgoing

    # A high outflow-to-inflow ratio can indicate onward
    # movement. This is only a screening signal.
    outflow_ratio = (
        outgoing / incoming if incoming > 0 else 0.0
    )

    # Simple explainable flags. These are not proof of crime.
    many_incoming = in_degree[account] >= 3
    many_outgoing = out_degree[account] >= 3

    rapid_distribution_candidate = (
        incoming > 0
        and outgoing > 0
        and outflow_ratio >= 0.70
    )

    metrics.append({
        "account_ref": account,
        "in_degree": in_degree[account],
        "out_degree": out_degree[account],
        "incoming_amount": round(incoming, 2),
        "outgoing_amount": round(outgoing, 2),
        "total_flow": round(total_flow, 2),
        "outflow_to_inflow_ratio": round(outflow_ratio, 4),
        "pagerank": pagerank[account],
        "betweenness_centrality": betweenness[account],
        "connected_component": component_map[account],
        "many_incoming_flag": int(many_incoming),
        "many_outgoing_flag": int(many_outgoing),
        "rapid_distribution_candidate": int(
            rapid_distribution_candidate
        ),
    })

metrics_df = pd.DataFrame(metrics)

metrics_df = metrics_df.sort_values(
    by=["rapid_distribution_candidate", "total_flow"],
    ascending=[False, False],
)


# -------------------------------------------------------
# 6. Export graph data and account metrics
# -------------------------------------------------------

metrics_path = OUTPUT_DIR / "account_graph_metrics.csv"
edges_path = OUTPUT_DIR / "account_graph_edges.csv"

metrics_df.to_csv(metrics_path, index=False)
edge_data.to_csv(edges_path, index=False)

print("\nAccount graph metrics:")
print(metrics_df.to_string(index=False))


# -------------------------------------------------------
# 7. Attach synthetic labels for evaluation only
# -------------------------------------------------------

# IMPORTANT:
# Synthetic labels are NOT used to build the graph or
# calculate the risk indicators above.
# They are attached only so we can inspect results.

if LABEL_FILE.exists():
    labels = pd.read_csv(LABEL_FILE)

    evaluation = metrics_df.merge(
        labels[["account_ref", "synthetic_label"]],
        on="account_ref",
        how="left",
    )

    evaluation_path = OUTPUT_DIR / "graph_metrics_with_labels.csv"

    evaluation.to_csv(evaluation_path, index=False)

    print("\nSynthetic-label comparison:")
    print(
        evaluation[
            [
                "account_ref",
                "rapid_distribution_candidate",
                "many_incoming_flag",
                "many_outgoing_flag",
                "synthetic_label",
            ]
        ].to_string(index=False)
    )


# -------------------------------------------------------
# 8. Visualize the transaction network
# -------------------------------------------------------

plt.figure(figsize=(14, 10))

position = nx.spring_layout(
    G,
    seed=42,
    k=1.2,
    iterations=100,
)

node_sizes = [
    500 + min((in_amount[node] + out_amount[node]) / 30, 2500)
    for node in G.nodes()
]

node_colors = [
    (
        "tomato"
        if metrics_df.set_index("account_ref")
        .loc[node, "rapid_distribution_candidate"] == 1
        else "skyblue"
    )
    for node in G.nodes()
]

nx.draw_networkx_nodes(
    G,
    position,
    node_size=node_sizes,
    node_color=node_colors,
    alpha=0.85,
)

nx.draw_networkx_labels(
    G,
    position,
    font_size=8,
)

nx.draw_networkx_edges(
    G,
    position,
    arrows=True,
    arrowsize=18,
    width=1.5,
    edge_color="gray",
    connectionstyle="arc3,rad=0.08",
)

edge_labels = {
    (source, target): f"₹{data['weight']:,.0f}"
    for source, target, data in G.edges(data=True)
}

nx.draw_networkx_edge_labels(
    G,
    position,
    edge_labels=edge_labels,
    font_size=7,
)

plt.title("MuleGuard 360 — Account Transaction Network")
plt.axis("off")
plt.tight_layout()

graph_image = OUTPUT_DIR / "account_transaction_graph.png"

plt.savefig(graph_image, dpi=200, bbox_inches="tight")
plt.close()

print("\nGraph analytics completed successfully!")
print("Metrics:", metrics_path)
print("Edges:", edges_path)
print("Visualization:", graph_image)
