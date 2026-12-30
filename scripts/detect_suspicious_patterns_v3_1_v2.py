
from collections import defaultdict, deque
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data")

TRANSACTION_FILE = (
    BASE_DIR / "synthetic/v3_1/transactions_v3.csv"
)

HISTORICAL_FILE = (
    BASE_DIR / "processed/v3_1/temporal/"
    "historical_features_v3_1.csv"
)

LABEL_FILE = (
    BASE_DIR / "synthetic/v3_1/account_labels_v3.csv"
)

# OUTPUT_DIR = (
#     BASE_DIR / "processed/v3_1/rule_detection"
# )
OUTPUT_DIR = (
    BASE_DIR / "processed/v3_1/rule_detection_v2"
)

CUTOFF = pd.Timestamp("2026-11-15 23:59:59", tz="UTC")

COLLECTION_WINDOW = pd.Timedelta(hours=24)
RAPID_WINDOW = pd.Timedelta(minutes=60)
REPEATED_WINDOW = pd.Timedelta(minutes=1000)

MIN_COLLECTION_INCOMING = 8
MIN_RAPID_MATCHES = 3
MIN_REPEATED_INCOMING = 8

# Illustrative dormancy threshold.
DORMANCY_THRESHOLD_HOURS = 120


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    transactions = pd.read_csv(TRANSACTION_FILE)

    historical = pd.read_csv(HISTORICAL_FILE)

    labels = pd.read_csv(LABEL_FILE)

    required = {
        "transaction_id",
        "sender_account",
        "receiver_account",
        "amount",
        "occurred_at",
        "status",
    }

    missing = required - set(transactions.columns)

    if missing:
        raise ValueError(f"Missing transaction columns: {missing}")

    transactions["occurred_at"] = pd.to_datetime(
        transactions["occurred_at"],
        utc=True,
        errors="coerce",
    )

    transactions["amount"] = pd.to_numeric(
        transactions["amount"],
        errors="coerce",
    )

    if transactions[list(required)].isna().any().any():
        raise ValueError("Missing values in required transaction fields")

    if transactions["transaction_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs found")

    if (transactions["amount"] <= 0).any():
        raise ValueError("Non-positive transaction amount found")

    if not set(transactions["status"]).issubset({"SUCCESS"}):
        raise ValueError("Unexpected transaction status found")

    # Only future-period events are replayed.
    transactions = transactions[
        transactions["occurred_at"] > CUTOFF
    ].copy()

    transactions = transactions.sort_values(
        ["occurred_at", "transaction_id"]
    ).reset_index(drop=True)

    return transactions, historical, labels


# ============================================================
# ALERT MANAGEMENT
# ============================================================

alerts = {}


def add_alert(
    account_ref,
    rule_name,
    event_time,
    transaction_ids,
    risk_score,
    explanation,
):

    key = (account_ref, rule_name)

    if key not in alerts:

        alerts[key] = {
            "account_ref": account_ref,
            "rule_name": rule_name,
            "first_detected_at": event_time,
            "last_detected_at": event_time,
            "risk_score": risk_score,
            "transaction_ids": set(),
            "explanation": explanation,
        }

    alert = alerts[key]

    alert["last_detected_at"] = max(
        alert["last_detected_at"],
        event_time,
    )

    alert["transaction_ids"].update(transaction_ids)

    alert["risk_score"] = max(
        alert["risk_score"],
        risk_score,
    )


# ============================================================
# ROLLING EVENT HELPERS
# ============================================================

def recent_events(events, current_time, window):

    return [
        event for event in events
        if current_time - window < event["time"] <= current_time
    ]


# ============================================================
# RULE 1: COLLECTION
# ============================================================

def detect_collection(incoming_events):

    for account_ref, events in incoming_events.items():

        queue = deque()

        for event in events:

            queue.append(event)

            while (
                queue
                and event["time"] - queue[0]["time"]
                > COLLECTION_WINDOW
            ):
                queue.popleft()

            if len(queue) >= MIN_COLLECTION_INCOMING:

                ids = [
                    item["transaction_id"]
                    for item in queue
                ]

                add_alert(
                    account_ref=account_ref,
                    rule_name="COLLECTION",
                    event_time=event["time"],
                    transaction_ids=ids,
                    risk_score=80,
                    explanation=(
                        f"{len(queue)} incoming transfers "
                        "within a rolling 24-hour window."
                    ),
                )


# ============================================================
# RULE 2: RAPID PASS-THROUGH
# ============================================================

def detect_rapid_pass_through(
    incoming_events,
    outgoing_events,
):

    for account_ref, incoming in incoming_events.items():

        outgoing = outgoing_events.get(account_ref, [])

        incoming = sorted(
            incoming,
            key=lambda x: (x["time"], x["transaction_id"]),
        )

        outgoing = sorted(
            outgoing,
            key=lambda x: (x["time"], x["transaction_id"]),
        )

        unmatched = []
        matches = []
        incoming_index = 0

        for out_event in outgoing:

            # Add incoming events that occurred before this outgoing event.
            while (
                incoming_index < len(incoming)
                and incoming[incoming_index]["time"]
                <= out_event["time"]
            ):
                unmatched.append(incoming[incoming_index])
                incoming_index += 1

            eligible = []

            for source in unmatched:

                age = out_event["time"] - source["time"]

                if age < pd.Timedelta(0):
                    continue

                if age > RAPID_WINDOW:
                    continue

                amount_ratio = (
                    out_event["amount"] / source["amount"]
                )

                if 0.50 <= amount_ratio <= 1.05:

                    eligible.append({
                        "source": source,
                        "age": age,
                        "amount_ratio": amount_ratio,
                    })

            if not eligible:
                continue

            # Prefer the closest eligible incoming event.
            # Break ties using the ratio closest to 0.90.
            best = min(
                eligible,
                key=lambda candidate: (
                    candidate["age"],
                    abs(candidate["amount_ratio"] - 0.90),
                    candidate["source"]["transaction_id"],
                ),
            )

            source = best["source"]

            # One-to-one matching: remove the selected incoming event.
            unmatched.remove(source)

            matches.append({
                "time": out_event["time"],
                "incoming_id": source["transaction_id"],
                "outgoing_id": out_event["transaction_id"],
                "amount_ratio": best["amount_ratio"],
                "holding_minutes": (
                    best["age"].total_seconds() / 60
                ),
            })

        # Evaluate matched pairs in a rolling 24-hour window.
        for match in matches:

            window_matches = [
                item for item in matches
                if (
                    match["time"] - COLLECTION_WINDOW
                    < item["time"] <= match["time"]
                )
            ]

            if len(window_matches) >= MIN_RAPID_MATCHES:

                ids = []

                for item in window_matches:
                    ids.extend([
                        item["incoming_id"],
                        item["outgoing_id"],
                    ])

                add_alert(
                    account_ref=account_ref,
                    rule_name="RAPID_PASS_THROUGH",
                    event_time=match["time"],
                    transaction_ids=ids,
                    risk_score=90,
                    explanation=(
                        f"{len(window_matches)} amount-compatible "
                        "incoming/outgoing pairs matched within "
                        "a 60-minute holding window and "
                        "24-hour observation window."
                    ),
                )


# ============================================================
# RULE 3: REPEATED AMOUNT PATTERN
# ============================================================

def detect_repeated_amounts(incoming_events):

    for account_ref, events in incoming_events.items():

        queue = deque()

        for event in events:

            queue.append(event)

            while (
                queue
                and event["time"] - queue[0]["time"]
                > REPEATED_WINDOW
            ):
                queue.popleft()

            if len(queue) < MIN_REPEATED_INCOMING:
                continue

            amounts = [
                item["amount"]
                for item in queue
            ]

            # Generator creates amounts within +/- Rs. 40
            # of a shared base amount.
            if max(amounts) - min(amounts) <= 80:

                ids = [
                    item["transaction_id"]
                    for item in queue
                ]

                add_alert(
                    account_ref=account_ref,
                    rule_name="REPEATED_AMOUNT_PATTERN",
                    event_time=event["time"],
                    transaction_ids=ids,
                    risk_score=85,
                    explanation=(
                        f"{len(queue)} incoming transfers "
                        "with amounts within an Rs. 80 range "
                        "over approximately 16.7 hours."
                    ),
                )


# ============================================================
# RULE 4: LAYERED MOVEMENT
# ============================================================

def detect_layered_movement(
    incoming_events,
    outgoing_events,
):

    MIN_FIRST_HOP_RATIO = 0.85
    MAX_FIRST_HOP_RATIO = 0.98

    MIN_SECOND_HOP_RATIO = 0.70
    MAX_SECOND_HOP_RATIO = 0.90

    for account_ref, incoming in incoming_events.items():

        outgoing = outgoing_events.get(account_ref, [])

        for first in incoming:

            for second in outgoing:

                # First hop must happen 10-90 minutes
                # after the original incoming transaction.
                first_hop_delay = (
                    second["time"] - first["time"]
                )

                if not (
                    pd.Timedelta(minutes=10)
                    <= first_hop_delay
                    <= pd.Timedelta(minutes=90)
                ):
                    continue

                first_hop_ratio = (
                    second["amount"] / first["amount"]
                )

                if not (
                    MIN_FIRST_HOP_RATIO
                    <= first_hop_ratio
                    <= MAX_FIRST_HOP_RATIO
                ):
                    continue

                intermediate = second["receiver"]

                next_events = outgoing_events.get(
                    intermediate,
                    [],
                )

                for third in next_events:

                    # Ensure the third event occurs AFTER
                    # the second-hop sender received the funds.
                    if third["time"] <= second["time"]:
                        continue

                    second_hop_delay = (
                        third["time"] - first["time"]
                    )

                    if not (
                        pd.Timedelta(hours=2)
                        <= second_hop_delay
                        <= pd.Timedelta(hours=8)
                    ):
                        continue

                    second_hop_ratio = (
                        third["amount"] / first["amount"]
                    )

                    if not (
                        MIN_SECOND_HOP_RATIO
                        <= second_hop_ratio
                        <= MAX_SECOND_HOP_RATIO
                    ):
                        continue

                    # Avoid cycles and self-return paths.
                    if third["receiver"] in {
                        account_ref,
                        intermediate,
                    }:
                        continue

                    if len({
                        first["transaction_id"],
                        second["transaction_id"],
                        third["transaction_id"],
                    }) != 3:
                        continue

                    add_alert(
                        account_ref=account_ref,
                        rule_name="LAYERED_MOVEMENT",
                        event_time=third["time"],
                        transaction_ids=[
                            first["transaction_id"],
                            second["transaction_id"],
                            third["transaction_id"],
                        ],
                        risk_score=95,
                        explanation=(
                            "Detected a chronologically valid "
                            "three-edge movement path with "
                            "amount-compatible first and "
                            "second hops."
                        ),
                    )


# ============================================================
# RULE 5: DORMANT REACTIVATION
# ============================================================

def detect_dormant_reactivation(
    incoming_events,
    outgoing_events,
    historical,
):

    historical = historical.set_index("account_ref")

    for account_ref, incoming in incoming_events.items():

        if account_ref not in historical.index:
            continue

        inactivity = historical.loc[
            account_ref,
            "inactivity_hours_at_cutoff",
        ]

        if pd.isna(inactivity):
            continue

        if inactivity < DORMANCY_THRESHOLD_HOURS:
            continue

        outgoing = outgoing_events.get(account_ref, [])

        # Combine incoming and outgoing events.
        combined_events = []

        for event in incoming:
            combined_events.append(("INCOMING", event))

        for event in outgoing:
            combined_events.append(("OUTGOING", event))

        combined_events.sort(
            key=lambda item: (
                item[1]["time"],
                item[1]["transaction_id"],
                item[0],
            )
        )

        recent_incoming = deque()
        recent_outgoing = deque()

        for direction, event in combined_events:

            current_time = event["time"]

            if direction == "INCOMING":
                recent_incoming.append(event)
            else:
                recent_outgoing.append(event)

            # Keep only events inside the rolling 24-hour window.
            window_start = current_time - COLLECTION_WINDOW

            while (
                recent_incoming
                and recent_incoming[0]["time"] <= window_start
            ):
                recent_incoming.popleft()

            while (
                recent_outgoing
                and recent_outgoing[0]["time"] <= window_start
            ):
                recent_outgoing.popleft()

            # Evaluate both directions at every event.
            if (
                len(recent_incoming) >= 5
                and len(recent_outgoing) >= 1
            ):

                transaction_ids = [
                    item["transaction_id"]
                    for item in recent_incoming
                ] + [
                    item["transaction_id"]
                    for item in recent_outgoing
                ]

                add_alert(
                    account_ref=account_ref,
                    rule_name="DORMANT_REACTIVATION",
                    event_time=current_time,
                    transaction_ids=transaction_ids,
                    risk_score=85,
                    explanation=(
                        f"Account had {inactivity:.1f} hours "
                        "of inactivity at the historical cutoff, "
                        "followed by at least five incoming "
                        "and one outgoing transfer within "
                        "a rolling 24-hour window."
                    ),
                )


# ============================================================
# EVENT REPLAY
# ============================================================

def build_event_stream(transactions):

    incoming = defaultdict(list)
    outgoing = defaultdict(list)

    for row in transactions.itertuples(index=False):

        event = {
            "transaction_id": row.transaction_id,
            "time": row.occurred_at,
            "amount": float(row.amount),
            "sender": row.sender_account,
            "receiver": row.receiver_account,
        }

        outgoing[row.sender_account].append(event)
        incoming[row.receiver_account].append(event)

    return incoming, outgoing


# ============================================================
# ALERT EXPORT
# ============================================================

def export_alerts(labels):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for alert in alerts.values():

        rows.append({
            "account_ref": alert["account_ref"],
            "rule_name": alert["rule_name"],
            "first_detected_at": alert["first_detected_at"],
            "last_detected_at": alert["last_detected_at"],
            "risk_score": alert["risk_score"],
            "transaction_count": len(alert["transaction_ids"]),
            "transaction_ids": json.dumps(
                sorted(alert["transaction_ids"])
            ),
            "explanation": alert["explanation"],
        })

    alert_df = pd.DataFrame(rows)

    if alert_df.empty:
        alert_df = pd.DataFrame(columns=[
            "account_ref",
            "rule_name",
            "first_detected_at",
            "last_detected_at",
            "risk_score",
            "transaction_count",
            "transaction_ids",
            "explanation",
        ])

    alert_df.to_csv(
        OUTPUT_DIR / "rule_alerts_v3_1.csv",
        index=False,
    )

    # Account-level evaluation.
    predicted_accounts = set(
        alert_df["account_ref"].unique()
    )

    actual_accounts = set(
        labels.loc[
            labels["synthetic_label"] == 1,
            "account_ref",
        ]
    )

    all_accounts = set(labels["account_ref"])

    tp = len(predicted_accounts & actual_accounts)
    fp = len(predicted_accounts - actual_accounts)
    fn = len(actual_accounts - predicted_accounts)
    tn = len(all_accounts - predicted_accounts - actual_accounts)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    metrics = {
        "accounts_evaluated": len(all_accounts),
        "accounts_alerted": len(predicted_accounts),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    with open(
        OUTPUT_DIR / "evaluation_metrics_v3_1.json",
        "w",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nACCOUNT-LEVEL EVALUATION")
    print("=" * 65)

    for key, value in metrics.items():
        print(f"{key:25s}: {value}")

    print("\nALERT DISTRIBUTION")

    if not alert_df.empty:
        print(
            alert_df["rule_name"]
            .value_counts()
            .to_string()
        )

    print("\nOUTPUT FILES")
    print(OUTPUT_DIR / "rule_alerts_v3_1.csv")
    print(OUTPUT_DIR / "evaluation_metrics_v3_1.json")


# ============================================================
# MAIN
# ============================================================

def main():

    global alerts

    print("Loading V3.1 datasets...")

    transactions, historical, labels = load_data()

    print("Future-period transactions:", len(transactions))

    print("\nBuilding account event streams...")

    incoming, outgoing = build_event_stream(transactions)

    alerts = {}

    print("Running collection detection...")
    detect_collection(incoming)

    print("Running rapid pass-through detection...")
    detect_rapid_pass_through(incoming, outgoing)

    print("Running repeated amount detection...")
    detect_repeated_amounts(incoming)

    print("Running layered movement detection...")
    detect_layered_movement(incoming, outgoing)

    print("Running dormant reactivation detection...")
    detect_dormant_reactivation(
        incoming,
        outgoing,
        historical,
    )

    print("\nExporting alerts and evaluation...")
    export_alerts(labels)

    print("\nDay 21 detection run completed.")


if __name__ == "__main__":
    main()
