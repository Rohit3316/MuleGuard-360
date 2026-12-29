from collections import defaultdict, deque
from decimal import Decimal
from pathlib import Path

import pandas as pd


# -------------------------------------------------------
# 1. Configuration
# -------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRANSACTION_FILE = (
    PROJECT_ROOT / "data" / "synthetic" / "synthetic_transactions.csv"
)

LABEL_FILE = (
    PROJECT_ROOT / "data" / "synthetic" / "account_labels.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "pass_through"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MATCHING_WINDOW_SECONDS = 24 * 60 * 60
RAPID_TRANSFER_SECONDS = 60 * 60


# -------------------------------------------------------
# 2. Load and validate transactions
# -------------------------------------------------------

df = pd.read_csv(TRANSACTION_FILE,dtype={"amount": "string"},)

required_columns = [
    "external_transaction_ref",
    "sender_account_ref",
    "receiver_account_ref",
    "amount",
    "occurred_at",
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df[required_columns].isnull().any().any():
    raise ValueError("Transaction data contains missing required values.")

df["amount"] = df["amount"].apply(Decimal)

if (df["amount"] <= 0).any():
    raise ValueError("Transaction amounts must be positive.")

if df["external_transaction_ref"].duplicated().any():
    raise ValueError("Duplicate transaction references detected.")

df["occurred_at"] = pd.to_datetime(
    df["occurred_at"],
    utc=True,
    errors="raise",
)

df = df.sort_values("occurred_at").reset_index(drop=True)

print("Transactions loaded:", len(df))


# -------------------------------------------------------
# 3. Create incoming and outgoing event streams
# -------------------------------------------------------

account_events = defaultdict(list)

for row in df.itertuples(index=False):

    timestamp = row.occurred_at.to_pydatetime()

    # Event priority 0 = outgoing, 1 = incoming.
    # This prevents matching transactions at exactly
    # the same timestamp.
    account_events[row.sender_account_ref].append(
        (
            timestamp,
            0,
            "OUT",
            row.amount,
            row.external_transaction_ref,
            row.receiver_account_ref,
        )
    )

    account_events[row.receiver_account_ref].append(
        (
            timestamp,
            1,
            "IN",
            row.amount,
            row.external_transaction_ref,
            row.sender_account_ref,
        )
    )


# -------------------------------------------------------
# 4. FIFO incoming-to-outgoing matching
# -------------------------------------------------------

account_results = []
matched_pairs = []

for account, events in account_events.items():

    events.sort(key=lambda event: (event[0], event[1]))

    # Each queue entry:
    # [remaining amount, timestamp, transaction ref, counterparty]
    incoming_queue = deque()

    total_incoming = Decimal("0")
    total_outgoing = Decimal("0")
    matched_outgoing = Decimal("0")
    fast_matched_amount = Decimal("0")

    incoming_sources = set()
    outgoing_destinations = set()

    matched_incoming_refs = set()
    fast_incoming_refs = set()

    weighted_holding_seconds = Decimal("0")
    matched_pair_count = 0
    fast_pair_count = 0

    for timestamp, priority, event_type, amount, tx_ref, counterparty in events:

        if event_type == "IN":

            total_incoming += amount
            incoming_sources.add(counterparty)

            incoming_queue.append([
                amount,
                timestamp,
                tx_ref,
                counterparty,
            ])

        else:

            total_outgoing += amount
            outgoing_destinations.add(counterparty)

            remaining_outgoing = amount

            # Discard funds older than the 24-hour
            # matching window.
            while incoming_queue:

                age = (
                    timestamp - incoming_queue[0][1]
                ).total_seconds()

                if age <= MATCHING_WINDOW_SECONDS:
                    break

                incoming_queue.popleft()

            # Match outgoing amount with earlier incoming funds.
            while remaining_outgoing > 0 and incoming_queue:

                available, received_time, incoming_ref, source = (
                    incoming_queue[0]
                )

                age_seconds = (
                    timestamp - received_time
                ).total_seconds()

                # Only match strictly later outgoing transactions.
                if age_seconds <= 0:
                    break

                matched_amount = min(
                    available,
                    remaining_outgoing,
                )

                matched_pairs.append({
    "account_ref": account,
    "incoming_transaction_ref": incoming_ref,
    "outgoing_transaction_ref": tx_ref,
    "source_account_ref": source,
    "destination_account_ref": counterparty,
    "matched_amount": float(matched_amount),
    "holding_seconds": age_seconds,
    "rapid_transfer_flag": int(
        age_seconds <= RAPID_TRANSFER_SECONDS
    ),
})

                matched_outgoing += matched_amount
                weighted_holding_seconds += (
                    matched_amount * Decimal(str(age_seconds))
                )

                matched_pair_count += 1
                matched_incoming_refs.add(incoming_ref)

                if age_seconds <= RAPID_TRANSFER_SECONDS:
                    fast_matched_amount += matched_amount
                    fast_pair_count += 1
                    fast_incoming_refs.add(incoming_ref)

                remaining_outgoing -= matched_amount
                available -= matched_amount

                if available == 0:
                    incoming_queue.popleft()
                else:
                    incoming_queue[0][0] = available

    average_holding_seconds = (
        float(weighted_holding_seconds / matched_outgoing)
        if matched_outgoing > 0
        else 0.0
    )

    pass_through_ratio = (
        float(matched_outgoing / total_incoming)
        if total_incoming > 0
        else 0.0
    )

    fast_pass_through_ratio = (
        float(fast_matched_amount / total_incoming)
        if total_incoming > 0
        else 0.0
    )

    account_results.append({
        "account_ref": account,
        "total_incoming": float(total_incoming),
        "total_outgoing": float(total_outgoing),
        "incoming_source_count": len(incoming_sources),
        "outgoing_destination_count": len(outgoing_destinations),
        "matched_outgoing_amount": float(matched_outgoing),
        "fast_matched_amount": float(fast_matched_amount),
        "matched_pair_count": matched_pair_count,
        "fast_pair_count": fast_pair_count,
        "matched_incoming_count": len(matched_incoming_refs),
        "fast_incoming_count": len(fast_incoming_refs),
        "pass_through_ratio": pass_through_ratio,
        "fast_pass_through_ratio": fast_pass_through_ratio,
        "average_holding_minutes": average_holding_seconds / 60,
    })


# -------------------------------------------------------
# 5. Build explainable account risk indicators
# -------------------------------------------------------

features = pd.DataFrame(account_results)

features["many_incoming_flag"] = (
    features["incoming_source_count"] >= 3
).astype(int)

features["many_outgoing_flag"] = (
    features["outgoing_destination_count"] >= 3
).astype(int)

features["high_pass_through_flag"] = (
    features["pass_through_ratio"] >= 0.70
).astype(int)

features["rapid_pass_through_flag"] = (
    features["fast_pass_through_ratio"] >= 0.50
).astype(int)

# Transparent experimental score, not a calibrated
# probability of criminal activity.
features["risk_score"] = (
    features["many_incoming_flag"] * 20
    + features["many_outgoing_flag"] * 15
    + features["high_pass_through_flag"] * 20
    + features["rapid_pass_through_flag"] * 30
)

features["risk_band"] = pd.cut(
    features["risk_score"],
    bins=[-1, 19, 39, 59, 85],
    labels=["LOW", "MODERATE", "HIGH", "VERY_HIGH"],
)


# -------------------------------------------------------
# 6. Attach synthetic labels for evaluation
# -------------------------------------------------------

labels = pd.read_csv(LABEL_FILE)

features = features.merge(
    labels[["account_ref", "synthetic_label"]],
    on="account_ref",
    how="left",
)

if features["synthetic_label"].isnull().any():
    raise ValueError("Some accounts have no synthetic label.")

features = features.sort_values(
    "risk_score",
    ascending=False,
)


# -------------------------------------------------------
# 7. Save outputs
# -------------------------------------------------------

features_path = OUTPUT_DIR / "account_pass_through_features.csv"

features.to_csv(features_path, index=False)

pairs_path = OUTPUT_DIR / "account_transaction_matching.csv"

# Detailed matched-pair records are created in the next
# extension; the feature-level FIFO calculations above
# are the primary Day 8 output.
pd.DataFrame(matched_pairs).to_csv(pairs_path, index=False)


# -------------------------------------------------------
# 8. Print results
# -------------------------------------------------------

display_columns = [
    "account_ref",
    "incoming_source_count",
    "outgoing_destination_count",
    "matched_outgoing_amount",
    "pass_through_ratio",
    "fast_pass_through_ratio",
    "average_holding_minutes",
    "risk_score",
    "risk_band",
    "synthetic_label",
]

print("\nTIME-AWARE ACCOUNT ANALYSIS")
print("---------------------------")

print(
    features[display_columns]
    .round(3)
    .to_string(index=False)
)

print("\nOutput saved:", features_path)
print("\nDay 8 analysis completed successfully!")
