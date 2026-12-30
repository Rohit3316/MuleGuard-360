
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

random.seed(42)

TOTAL_ACCOUNTS = 500
SUSPICIOUS_ACCOUNTS = 50
NORMAL_ACCOUNTS = TOTAL_ACCOUNTS - SUSPICIOUS_ACCOUNTS

BASE_DATE = datetime(2026, 11, 1, tzinfo=timezone.utc)

OUTPUT_DIR = Path("data/synthetic/v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# ACCOUNT GENERATION
# --------------------------------------------------

accounts = []
labels = []
transactions = []

normal_refs = [
    f"MG-V2-N{i:04d}" for i in range(1, NORMAL_ACCOUNTS + 1)
]

suspicious_refs = [
    f"MG-V2-S{i:04d}" for i in range(1, SUSPICIOUS_ACCOUNTS + 1)
]

scenario_types = (
    ["COLLECTION"] * 10
    + ["RAPID_PASS_THROUGH"] * 10
    + ["LAYERED_MOVEMENT"] * 10
    + ["DORMANT_REACTIVATION"] * 10
    + ["REPEATED_AMOUNT_PATTERN"] * 10
)

random.shuffle(scenario_types)

for i, account_ref in enumerate(normal_refs, start=1):
    account_type = random.choices(
        ["SAVINGS", "CURRENT", "SALARY", "MERCHANT"],
        weights=[55, 20, 15, 10],
        k=1
    )[0]

    accounts.append({
        "account_ref": account_ref,
        "customer_ref": f"MG-V2-C{i:04d}",
        "account_type": account_type,
        "opened_at": (
            BASE_DATE - timedelta(days=random.randint(90, 1500))
        ).isoformat(),
        "account_segment": "NORMAL"
    })

    labels.append({
        "account_ref": account_ref,
        "synthetic_label": 0,
        "scenario_type": "NORMAL",
        "label_source": "SYNTHETIC"
    })


for i, account_ref in enumerate(suspicious_refs, start=1):
    accounts.append({
        "account_ref": account_ref,
        "customer_ref": f"MG-V2-C{NORMAL_ACCOUNTS + i:04d}",
        "account_type": random.choice(["SAVINGS", "CURRENT"]),
        "opened_at": (
            BASE_DATE - timedelta(days=random.randint(60, 900))
        ).isoformat(),
        "account_segment": "SIMULATED_SUSPICIOUS"
    })

    labels.append({
        "account_ref": account_ref,
        "synthetic_label": 1,
        "scenario_type": scenario_types[i - 1],
        "label_source": "SYNTHETIC"
    })


# --------------------------------------------------
# TRANSACTION HELPER
# --------------------------------------------------

transaction_counter = 1


def add_transaction(sender, receiver, amount, occurred_at):
    global transaction_counter

    if sender == receiver:
        return

    transactions.append({
        "transaction_id": f"MGV2-TXN-{transaction_counter:07d}",
        "sender_account": sender,
        "receiver_account": receiver,
        "amount": round(float(amount), 2),
        "currency": "INR",
        "transaction_type": "TRANSFER",
        "channel": random.choice(
            ["UPI", "IMPS", "NEFT", "MOBILE_BANKING"]
        ),
        "occurred_at": occurred_at.isoformat(),
        "status": "SUCCESS"
    })

    transaction_counter += 1


def random_time(start_day=0, end_day=29):
    day = random.randint(start_day, end_day)
    seconds = random.randint(0, 86399)

    return BASE_DATE + timedelta(days=day, seconds=seconds)


def choose_normal(exclude=None):
    choices = normal_refs

    if exclude is not None:
        choices = [x for x in normal_refs if x != exclude]

    return random.choice(choices)


# --------------------------------------------------
# NORMAL ACCOUNT ACTIVITY
# --------------------------------------------------

# Ordinary customers, salary accounts, merchants and
# legitimate high-activity accounts.

for account_ref in normal_refs:

    account_type = next(
        a["account_type"]
        for a in accounts
        if a["account_ref"] == account_ref
    )

    if account_type == "MERCHANT":
        transaction_count = random.randint(20, 45)
    elif random.random() < 0.15:
        # Some legitimate customers are highly active.
        transaction_count = random.randint(18, 35)
    else:
        transaction_count = random.randint(4, 14)

    for _ in range(transaction_count):
        receiver = choose_normal(exclude=account_ref)

        if account_type == "SALARY":
            amount = random.uniform(1000, 25000)
        elif account_type == "MERCHANT":
            amount = random.uniform(100, 12000)
        else:
            amount = random.uniform(200, 18000)

        add_transaction(
            account_ref,
            receiver,
            amount,
            random_time()
        )


# --------------------------------------------------
# LEGITIMATE PASS-THROUGH ACTIVITY
# --------------------------------------------------

# Some normal business accounts receive funds and later
# pay suppliers. This creates realistic borderline cases.

legitimate_pass_through_accounts = random.sample(normal_refs, 35)

for account_ref in legitimate_pass_through_accounts:

    received = 0.0
    start = random_time(3, 20)

    for _ in range(random.randint(3, 6)):
        amount = random.uniform(3000, 15000)
        received += amount

        add_transaction(
            choose_normal(exclude=account_ref),
            account_ref,
            amount,
            start + timedelta(minutes=random.randint(0, 180))
        )

    outgoing_total = 0.0

    for _ in range(random.randint(2, 5)):
        amount = received * random.uniform(0.10, 0.30)
        outgoing_total += amount

        add_transaction(
            account_ref,
            choose_normal(exclude=account_ref),
            amount,
            start + timedelta(hours=random.randint(4, 72))
        )


# --------------------------------------------------
# SUSPICIOUS ACCOUNT SCENARIOS
# --------------------------------------------------

for account_ref, scenario in zip(suspicious_refs, scenario_types):

    # 1. COLLECTION:
    # Many accounts send money to one account.
    if scenario == "COLLECTION":

        start = random_time(5, 24)

        for _ in range(random.randint(8, 16)):
            add_transaction(
                choose_normal(),
                account_ref,
                random.uniform(1500, 18000),
                start + timedelta(minutes=random.randint(0, 1200))
            )

        for _ in range(random.randint(1, 3)):
            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(10000, 45000),
                start + timedelta(hours=random.randint(2, 30))
            )

    # 2. RAPID PASS-THROUGH:
    # Incoming funds are followed by outgoing transfers
    # after short holding periods.
    elif scenario == "RAPID_PASS_THROUGH":

        start = random_time(5, 24)

        for _ in range(random.randint(4, 9)):
            amount = random.uniform(3000, 18000)
            incoming_time = start + timedelta(
                minutes=random.randint(0, 500)
            )

            add_transaction(
                choose_normal(),
                account_ref,
                amount,
                incoming_time
            )

            outgoing_amount = amount * random.uniform(0.75, 0.98)

            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                outgoing_amount,
                incoming_time + timedelta(
                    minutes=random.randint(5, 45)
                )
            )

    # 3. LAYERED MOVEMENT:
    # Funds move through multiple intermediary accounts.
    elif scenario == "LAYERED_MOVEMENT":

        start = random_time(5, 24)
        intermediate_accounts = random.sample(normal_refs, 3)

        for _ in range(random.randint(3, 7)):
            amount = random.uniform(5000, 25000)

            first_hop = random.choice(intermediate_accounts)
            second_hop = random.choice(
                [x for x in intermediate_accounts if x != first_hop]
            )

            event_time = start + timedelta(
                minutes=random.randint(0, 800)
            )

            add_transaction(
                choose_normal(),
                account_ref,
                amount,
                event_time
            )

            add_transaction(
                account_ref,
                first_hop,
                amount * random.uniform(0.85, 0.98),
                event_time + timedelta(minutes=random.randint(10, 90))
            )

            add_transaction(
                first_hop,
                second_hop,
                amount * random.uniform(0.70, 0.90),
                event_time + timedelta(hours=random.randint(2, 8))
            )

    # 4. DORMANT REACTIVATION:
    # A few early transactions, a long inactive period,
    # followed by a burst of activity.
    elif scenario == "DORMANT_REACTIVATION":

        for _ in range(random.randint(2, 4)):
            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(500, 3000),
                random_time(0, 4)
            )

        reactivation_time = random_time(25, 28)

        for _ in range(random.randint(5, 10)):
            add_transaction(
                choose_normal(),
                account_ref,
                random.uniform(5000, 30000),
                reactivation_time + timedelta(
                    minutes=random.randint(0, 600)
                )
            )

        for _ in range(random.randint(2, 4)):
            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(5000, 25000),
                reactivation_time + timedelta(
                    hours=random.randint(1, 18)
                )
            )

    # 5. REPEATED AMOUNT PATTERN:
    # Multiple senders transfer similar amounts.
    # This is a simulated pattern, not proof of structuring.
    elif scenario == "REPEATED_AMOUNT_PATTERN":

        start = random_time(5, 24)
        repeated_amount = random.uniform(9000, 9900)

        for _ in range(random.randint(8, 15)):
            amount = repeated_amount + random.uniform(-40, 40)

            add_transaction(
                choose_normal(),
                account_ref,
                amount,
                start + timedelta(minutes=random.randint(0, 1000))
            )

        for _ in range(random.randint(2, 4)):
            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(15000, 40000),
                start + timedelta(hours=random.randint(2, 30))
            )


# --------------------------------------------------
# DATAFRAME CREATION AND SORTING
# --------------------------------------------------

accounts_df = pd.DataFrame(accounts)
labels_df = pd.DataFrame(labels)
transactions_df = pd.DataFrame(transactions)

transactions_df["occurred_at"] = pd.to_datetime(
    transactions_df["occurred_at"],
    utc=True
)

transactions_df = transactions_df.sort_values(
    "occurred_at"
).reset_index(drop=True)

transactions_df["occurred_at"] = (
    transactions_df["occurred_at"].astype(str)
)


# --------------------------------------------------
# SAVE DATASETS
# --------------------------------------------------

accounts_path = OUTPUT_DIR / "accounts_v2.csv"
transactions_path = OUTPUT_DIR / "transactions_v2.csv"
labels_path = OUTPUT_DIR / "account_labels_v2.csv"

accounts_df.to_csv(accounts_path, index=False)
transactions_df.to_csv(transactions_path, index=False)
labels_df.to_csv(labels_path, index=False)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\nDAY 10 SYNTHETIC DATA GENERATION")
print("--------------------------------")

print("Accounts:", len(accounts_df))
print("Transactions:", len(transactions_df))
print("Labels:", len(labels_df))

print("\nLabel distribution:")
print(labels_df["synthetic_label"].value_counts())

print("\nScenario distribution:")
print(labels_df["scenario_type"].value_counts())

print("\nValidation:")
print(
    "Duplicate transaction IDs:",
    transactions_df["transaction_id"].duplicated().sum()
)

print(
    "Missing transaction values:",
    transactions_df.isnull().sum().sum()
)

known_accounts = set(accounts_df["account_ref"])

unknown_senders = (
    set(transactions_df["sender_account"]) - known_accounts
)

unknown_receivers = (
    set(transactions_df["receiver_account"]) - known_accounts
)

print("Unknown sender accounts:", len(unknown_senders))
print("Unknown receiver accounts:", len(unknown_receivers))
print("Non-positive amounts:", (transactions_df["amount"] <= 0).sum())

print("\nSaved files:")
print(accounts_path)
print(transactions_path)
print(labels_path)

print("\nDay 10 data generation completed.")
