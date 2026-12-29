from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

# Reproducible output: the same seed produces the same dataset.
random.seed(42)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"

TRANSACTIONS_FILE = OUTPUT_DIR / "synthetic_transactions.csv"
LABELS_FILE = OUTPUT_DIR / "account_labels.csv"

CURRENCY = "INR"
START_TIME = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)

# Account groups
normal_accounts = [
    f"MG-SYN-N{i:03d}" for i in range(1, 7)
]

simulated_mules = [
    "MG-SYN-M001",
    "MG-SYN-M002",
]

destination_accounts = [
    f"MG-SYN-D{i:03d}" for i in range(1, 5)
]

all_accounts = normal_accounts + simulated_mules + destination_accounts

transactions: list[dict] = []
sequence = 1


def add_transaction(
    sender: str,
    receiver: str,
    amount: Decimal,
    occurred_at: datetime,
    scenario_type: str,
) -> None:
    """Add one synthetic transaction to the dataset."""
    global sequence

    if sender == receiver:
        raise ValueError("Sender and receiver cannot be the same.")

    transactions.append({
        "external_transaction_ref": f"TXN-SYN-{sequence:06d}",
        "sender_account_ref": sender,
        "receiver_account_ref": receiver,
        "amount": f"{amount:.2f}",
        "currency": CURRENCY,
        "transaction_status": "SUCCESS",
        "occurred_at": occurred_at.isoformat(),
        "scenario_type": scenario_type,
    })

    sequence += 1


# ---------------------------------------------------------
# Scenario 1: Normal customer transactions
# ---------------------------------------------------------
# Normal accounts transfer money to one another over
# multiple days, with varied amounts and timings.

for day in range(5):
    for _ in range(4):
        sender, receiver = random.sample(normal_accounts, 2)

        amount = Decimal(
            str(random.randint(500, 12000))
        ).quantize(Decimal("0.01"))

        occurred_at = START_TIME + timedelta(
            days=day,
            hours=random.randint(0, 8),
            minutes=random.randint(0, 59),
        )

        add_transaction(
            sender,
            receiver,
            amount,
            occurred_at,
            "NORMAL_CUSTOMER_ACTIVITY",
        )


# ---------------------------------------------------------
# Scenario 2: Multiple accounts send money to M001
# ---------------------------------------------------------
# This creates a many-to-one pattern.

collection_start = START_TIME + timedelta(days=5)

for index, sender in enumerate(normal_accounts[:4]):
    amount = Decimal(random.randint(8000, 20000)).quantize(
        Decimal("0.01")
    )

    occurred_at = collection_start + timedelta(
        minutes=index * 12
    )

    add_transaction(
        sender,
        "MG-SYN-M001",
        amount,
        occurred_at,
        "MANY_TO_ONE_COLLECTION",
    )


# ---------------------------------------------------------
# Scenario 3: M001 rapidly transfers funds to M002
# ---------------------------------------------------------
# This creates an incoming-then-outgoing pattern.

m001_received = sum(
    Decimal(tx["amount"])
    for tx in transactions
    if tx["receiver_account_ref"] == "MG-SYN-M001"
)

m001_outgoing = (m001_received * Decimal("0.92")).quantize(
    Decimal("0.01")
)

m001_outgoing_time = collection_start + timedelta(minutes=65)

add_transaction(
    "MG-SYN-M001",
    "MG-SYN-M002",
    m001_outgoing,
    m001_outgoing_time,
    "RAPID_ONWARD_TRANSFER",
)


# ---------------------------------------------------------
# Scenario 4: M002 distributes money to multiple accounts
# ---------------------------------------------------------
# This creates a one-to-many distribution pattern.

distribution_amounts = [
    Decimal("15000.00"),
    Decimal("12000.00"),
    Decimal("10000.00"),
]

for index, amount in enumerate(distribution_amounts):
    add_transaction(
        "MG-SYN-M002",
        destination_accounts[index],
        amount,
        m001_outgoing_time + timedelta(minutes=15 + index * 10),
        "ONE_TO_MANY_DISTRIBUTION",
    )


# ---------------------------------------------------------
# Scenario 5: Additional movement from M001
# ---------------------------------------------------------
# A second collection and onward transfer on another day.

second_collection_time = START_TIME + timedelta(days=7)

for index, sender in enumerate(normal_accounts[2:6]):
    amount = Decimal(random.randint(5000, 10000)).quantize(
        Decimal("0.01")
    )

    add_transaction(
        sender,
        "MG-SYN-M001",
        amount,
        second_collection_time + timedelta(minutes=index * 8),
        "MANY_TO_ONE_COLLECTION",
    )

second_received = sum(
    Decimal(tx["amount"])
    for tx in transactions
    if tx["receiver_account_ref"] == "MG-SYN-M001"
    and datetime.fromisoformat(tx["occurred_at"]) >= second_collection_time
)

add_transaction(
    "MG-SYN-M001",
    destination_accounts[3],
    (second_received * Decimal("0.85")).quantize(Decimal("0.01")),
    second_collection_time + timedelta(minutes=45),
    "RAPID_ONWARD_TRANSFER",
)


# ---------------------------------------------------------
# Write transaction CSV
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

transaction_fields = [
    "external_transaction_ref",
    "sender_account_ref",
    "receiver_account_ref",
    "amount",
    "currency",
    "transaction_status",
    "occurred_at",
    "scenario_type",
]

transactions.sort(key=lambda row: row["occurred_at"])

with TRANSACTIONS_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=transaction_fields)
    writer.writeheader()
    writer.writerows(transactions)


# ---------------------------------------------------------
# Write synthetic account labels
# ---------------------------------------------------------

label_fields = [
    "account_ref",
    "synthetic_label",
    "scenario_type",
    "label_source",
]

labels = []

for account in all_accounts:
    is_simulated_mule = account in simulated_mules

    labels.append({
        "account_ref": account,
        "synthetic_label": 1 if is_simulated_mule else 0,
        "scenario_type": (
            "SIMULATED_MULE"
            if is_simulated_mule
            else "NORMAL_OR_DESTINATION_ACCOUNT"
        ),
        "label_source": "SYNTHETIC",
    })

with LABELS_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=label_fields)
    writer.writeheader()
    writer.writerows(labels)


# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------

print("\nMuleGuard 360 — Synthetic Data Generation")
print("-----------------------------------------")
print(f"Transactions generated : {len(transactions)}")
print(f"Unique accounts        : {len(all_accounts)}")
print(f"Simulated mule labels  : {len(simulated_mules)}")
print(f"Normal labels          : {len(all_accounts) - len(simulated_mules)}")
print(f"\nTransactions file: {TRANSACTIONS_FILE}")
print(f"Labels file      : {LABELS_FILE}")

print("\nScenario distribution:")

scenario_counts: dict[str, int] = {}

for tx in transactions:
    scenario = tx["scenario_type"]
    scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1

for scenario, count in sorted(scenario_counts.items()):
    print(f"{scenario:30s}: {count}")

print("\nSynthetic data generation completed successfully!")
