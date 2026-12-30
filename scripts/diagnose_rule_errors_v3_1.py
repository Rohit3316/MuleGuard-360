
import pandas as pd
from pathlib import Path

TX_FILE = "data/synthetic/v3_1/transactions_v3.csv"
LABEL_FILE = "data/synthetic/v3_1/account_labels_v3.csv"
HIST_FILE = (
    "data/processed/v3_1/temporal/"
    "historical_features_v3_1.csv"
)
ALERT_FILE = (
    "data/processed/v3_1/rule_detection/"
    "rule_alerts_v3_1.csv"
)

cutoff = pd.Timestamp("2026-11-15 23:59:59", tz="UTC")

tx = pd.read_csv(TX_FILE)
labels = pd.read_csv(LABEL_FILE)
historical = pd.read_csv(HIST_FILE)
alerts = pd.read_csv(ALERT_FILE)

tx["occurred_at"] = pd.to_datetime(
    tx["occurred_at"], utc=True
)

future = tx[tx["occurred_at"] > cutoff].copy()

# Identify false-positive and false-negative accounts.
alerted = set(alerts["account_ref"])
actual = set(
    labels.loc[
        labels["synthetic_label"] == 1,
        "account_ref"
    ]
)

normal = set(
    labels.loc[
        labels["synthetic_label"] == 0,
        "account_ref"
    ]
)

false_positives = sorted(alerted & normal)
false_negatives = sorted(actual - alerted)

# Account-level history.
history = historical[
    [
        "account_ref",
        "inactivity_hours_at_cutoff",
        "incoming_count",
        "outgoing_count",
    ]
].copy()

def inspect_account(account_ref):

    account_tx = future[
        (future["sender_account"] == account_ref)
        | (future["receiver_account"] == account_ref)
    ].copy()

    incoming = account_tx[
        account_tx["receiver_account"] == account_ref
    ]

    outgoing = account_tx[
        account_tx["sender_account"] == account_ref
    ]

    incoming = incoming.sort_values("occurred_at")
    outgoing = outgoing.sort_values("occurred_at")

    rule_names = sorted(
        alerts.loc[
            alerts["account_ref"] == account_ref,
            "rule_name"
        ].unique()
    )

    hist = history[
        history["account_ref"] == account_ref
    ]

    inactivity = (
        hist["inactivity_hours_at_cutoff"].iloc[0]
        if not hist.empty else None
    )

    # Amount matching candidates for layered movement.
    candidate_paths = []

    for first in incoming.itertuples(index=False):

        for second in outgoing.itertuples(index=False):

            delay1 = (
                second.occurred_at - first.occurred_at
            ).total_seconds() / 60

            if not 10 <= delay1 <= 90:
                continue

            ratio1 = second.amount / first.amount

            intermediate = second.receiver_account

            next_tx = future[
                future["sender_account"] == intermediate
            ]

            for third in next_tx.itertuples(index=False):

                delay2 = (
                    third.occurred_at - first.occurred_at
                ).total_seconds() / 3600

                if not 2 <= delay2 <= 8:
                    continue

                ratio2 = third.amount / first.amount

                candidate_paths.append({
                    "first_delay_min": round(delay1, 2),
                    "second_delay_hours": round(delay2, 2),
                    "first_hop_ratio": round(ratio1, 3),
                    "second_hop_ratio": round(ratio2, 3),
                    "first_amount": first.amount,
                    "first_hop_amount": second.amount,
                    "second_hop_amount": third.amount,
                    "destination": third.receiver_account,
                })

    print("\n" + "=" * 90)
    print("ACCOUNT:", account_ref)
    print("RULES:", rule_names)
    print("HISTORICAL INACTIVITY HOURS:", inactivity)

    print("FUTURE INCOMING:", len(incoming))
    print("FUTURE OUTGOING:", len(outgoing))

    print(
        "INCOMING TOTAL:",
        round(incoming["amount"].sum(), 2)
    )

    print(
        "OUTGOING TOTAL:",
        round(outgoing["amount"].sum(), 2)
    )

    print(
        "INCOMING AMOUNT MEDIAN:",
        round(incoming["amount"].median(), 2)
        if len(incoming) else None
    )

    print(
        "OUTGOING AMOUNT MEDIAN:",
        round(outgoing["amount"].median(), 2)
        if len(outgoing) else None
    )

    print("LAYERED CANDIDATE PATHS:", len(candidate_paths))

    if candidate_paths:
        print("\nFIRST 5 CANDIDATE PATHS:")
        print(
            pd.DataFrame(candidate_paths)
            .head(5)
            .to_string(index=False)
        )

    print("\nINCOMING TRANSACTIONS:")
    print(
        incoming[
            ["transaction_id", "amount", "occurred_at"]
        ].head(10).to_string(index=False)
    )

    print("\nOUTGOING TRANSACTIONS:")
    print(
        outgoing[
            ["transaction_id", "amount", "occurred_at"]
        ].head(10).to_string(index=False)
    )


print("\nFALSE POSITIVE ACCOUNT DIAGNOSTICS")
for account in false_positives:
    inspect_account(account)

print("\n\nMISSED SUSPICIOUS ACCOUNT DIAGNOSTICS")
for account in false_negatives:
    inspect_account(account)
