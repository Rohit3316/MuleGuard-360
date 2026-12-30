import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
random.seed(SEED)

TOTAL_ACCOUNTS = 1000
SUSPICIOUS_ACCOUNTS = 100
NORMAL_ACCOUNTS = TOTAL_ACCOUNTS - SUSPICIOUS_ACCOUNTS

BASE_DATE = datetime(2026, 11, 1, tzinfo=timezone.utc)

# Historical observation: Nov 1–15
CUTOFF_DATE = datetime(
    2026, 11, 15, 23, 59, 59,
    tzinfo=timezone.utc
)

# Future outcome: Nov 16–30

# OUTPUT_DIR = Path("data/synthetic/v3")
OUTPUT_DIR = Path("data/synthetic/v3_1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# ACCOUNT AND LABEL INITIALIZATION
# ==================================================

accounts = []
labels = []
transactions = []

normal_refs = [
    f"MG-V3-N{i:04d}"
    for i in range(1, NORMAL_ACCOUNTS + 1)
]

suspicious_refs = [
    f"MG-V3-S{i:04d}"
    for i in range(1, SUSPICIOUS_ACCOUNTS + 1)
]

scenario_types = (
    ["COLLECTION"] * 20
    + ["RAPID_PASS_THROUGH"] * 20
    + ["LAYERED_MOVEMENT"] * 20
    + ["DORMANT_REACTIVATION"] * 20
    + ["REPEATED_AMOUNT_PATTERN"] * 20
)

random.shuffle(scenario_types)

# Historical profiles are independent of the target
# for ordinary accounts. Dormant reactivation accounts
# receive a dormant history, matched by normal controls.

history_profiles = [
    "REGULAR",
    "OUTGOING_ONLY",
    "LOW_VALUE",
    "LOW_ACTIVITY",
    "DORMANT"
]


# ==================================================
# CREATE ACCOUNTS
# ==================================================

account_types = {}

for account_ref in normal_refs + suspicious_refs:

    account_type = random.choices(
        ["SAVINGS", "CURRENT", "SALARY", "MERCHANT"],
        weights=[55, 20, 15, 10],
        k=1
    )[0]

    account_types[account_ref] = account_type

    accounts.append({
        "account_ref": account_ref,
        "customer_ref": f"CUSTOMER-{account_ref}",
        "account_type": account_type,
        "opened_at": (
            BASE_DATE - timedelta(
                days=random.randint(90, 1500)
            )
        ).isoformat(),
        "account_segment": "RETAIL"
    })


# Create labels.
# These labels describe the simulated future outcome,
# not a verified real-world criminal classification.

scenario_by_account = {}

for account_ref, scenario in zip(
    suspicious_refs,
    scenario_types
):
    scenario_by_account[account_ref] = scenario

for account_ref in normal_refs:

    labels.append({
        "account_ref": account_ref,
        "synthetic_label": 0,
        "scenario_type": "NORMAL",
        "label_source": "SYNTHETIC"
    })

for account_ref in suspicious_refs:

    labels.append({
        "account_ref": account_ref,
        "synthetic_label": 1,
        "scenario_type": scenario_by_account[account_ref],
        "label_source": "SYNTHETIC"
    })


# ==================================================
# TRANSACTION HELPER FUNCTIONS
# ==================================================

transaction_counter = 1


def add_transaction(
    sender,
    receiver,
    amount,
    occurred_at
):

    global transaction_counter

    if sender == receiver:
        return

    transactions.append({
        "transaction_id": f"MGV3-TXN-{transaction_counter:08d}",
        "sender_account": sender,
        "receiver_account": receiver,
        "amount": round(float(amount), 2),
        "currency": "INR",
        "transaction_type": "TRANSFER",
        "channel": random.choice([
            "UPI",
            "IMPS",
            "NEFT",
            "MOBILE_BANKING"
        ]),
        "occurred_at": occurred_at.isoformat(),
        "status": "SUCCESS"
    })

    transaction_counter += 1


def random_time(start_day, end_day):

    day = random.randint(start_day, end_day)
    seconds = random.randint(0, 86399)

    return BASE_DATE + timedelta(
        days=day,
        seconds=seconds
    )


def choose_normal(exclude=None):

    choices = normal_refs

    if exclude is not None:
        choices = [
            ref for ref in normal_refs
            if ref != exclude
        ]

    return random.choice(choices)


# ==================================================
# HISTORICAL ACTIVITY GENERATION
# NOVEMBER 1–15
# ==================================================

def generate_history(account_ref, profile):

    # Regular account:
    # Incoming and outgoing transactions.

    if profile == "REGULAR":

        for _ in range(random.randint(3, 10)):

            add_transaction(
                account_ref,
                choose_historical_counterparty(exclude=account_ref),
                random.uniform(1000, 25000),
                random_time(0, 14)
            )

        for _ in range(random.randint(2, 8)):

            add_transaction(
                choose_historical_counterparty(exclude=account_ref),
                account_ref,
                random.uniform(1000, 25000),
                random_time(0, 14)
            )

    # Outgoing-only account:
    # Legitimate examples such as payment-only accounts.

    elif profile == "OUTGOING_ONLY":

        for _ in range(random.randint(2, 7)):

            add_transaction(
                account_ref,
                choose_historical_counterparty(exclude=account_ref),
                random.uniform(500, 15000),
                random_time(0, 14)
            )

    # Low-value account:
    # Both incoming and outgoing amounts are small.

    elif profile == "LOW_VALUE":

        for _ in range(random.randint(2, 8)):

            add_transaction(
                account_ref,
                choose_historical_counterparty(exclude=account_ref),
                random.uniform(300, 3000),
                random_time(0, 14)
            )

        for _ in range(random.randint(2, 8)):

            add_transaction(
                choose_historical_counterparty(exclude=account_ref),
                account_ref,
                random.uniform(300, 3000),
                random_time(0, 14)
            )

    # Low-activity account:
    # Very few historical transactions.

    elif profile == "LOW_ACTIVITY":

        for _ in range(random.randint(1, 3)):

            add_transaction(
                account_ref,
                choose_historical_counterparty(exclude=account_ref),
                random.uniform(500, 12000),
                random_time(0, 14)
            )

        if random.random() < 0.5:

            add_transaction(
                choose_historical_counterparty(exclude=account_ref),
                account_ref,
                random.uniform(500, 12000),
                random_time(0, 14)
            )

    # Dormant account:
    # Active early, then inactive before cutoff.

    elif profile == "DORMANT":

        for _ in range(random.randint(3, 8)):

            direction = random.choice([
                "INCOMING",
                "OUTGOING"
            ])

            amount = random.uniform(500, 12000)
            event_time = random_time(0, 7)

            if direction == "INCOMING":

                add_transaction(
                    choose_historical_counterparty(exclude=account_ref),
                    account_ref,
                    amount,
                    event_time
                )

            else:

                add_transaction(
                    account_ref,
                    choose_historical_counterparty(exclude=account_ref),
                    amount,
                    event_time
                )


# Assign profiles to accounts.
# Each suspicious scenario gets the same general mix
# except dormant reactivation, which needs a dormant
# historical period by definition.

profile_by_account = {}

for account_ref in normal_refs:

    profile = random.choice(history_profiles)
    profile_by_account[account_ref] = profile

for account_ref in suspicious_refs:

    scenario = scenario_by_account[account_ref]

    if scenario == "DORMANT_REACTIVATION":
        profile = "DORMANT"
    else:
        profile = random.choice([
            "REGULAR",
            "OUTGOING_ONLY",
            "LOW_VALUE",
            "LOW_ACTIVITY"
        ])

    profile_by_account[account_ref] = profile


# Historical counterparties are selected from accounts
# that are not assigned the DORMANT profile.
#
# This allows normal and suspicious non-dormant accounts
# to receive comparable background transaction activity.
# Dormant accounts remain excluded as counterparties so
# their historical inactivity is preserved.

historical_counterparty_pool = [
    ref
    for ref, profile in profile_by_account.items()
    if profile != "DORMANT"
]


def choose_historical_counterparty(exclude=None):

    choices = historical_counterparty_pool

    if exclude is not None:
        choices = [
            ref for ref in historical_counterparty_pool
            if ref != exclude
        ]

    return random.choice(choices)
# Generate historical transactions for every account.

for account_ref, profile in profile_by_account.items():

    generate_history(account_ref, profile)


# ==================================================
# NORMAL FUTURE ACTIVITY
# NOVEMBER 16–30
# ==================================================

for account_ref in normal_refs:

    profile = profile_by_account[account_ref]

    # Dormant normal accounts:
    # Some remain inactive; some resume with limited
    # ordinary activity. They do not receive a suspicious
    # collection or rapid-transfer burst.

    if profile == "DORMANT":

        if random.random() < 0.5:
            continue

        for _ in range(random.randint(1, 3)):

            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(500, 5000),
                random_time(15, 29)
            )

        continue

    # Some normal accounts have no future activity.

    if random.random() < 0.15:
        continue

    # Ordinary outgoing activity.

    for _ in range(random.randint(2, 7)):

        if profile == "LOW_VALUE":
            amount = random.uniform(300, 3000)
        else:
            amount = random.uniform(500, 15000)

        add_transaction(
            account_ref,
            choose_normal(exclude=account_ref),
            amount,
            random_time(15, 29)
        )

    # Some accounts receive funds too.

    if profile != "OUTGOING_ONLY":

        for _ in range(random.randint(1, 5)):

            if profile == "LOW_VALUE":
                amount = random.uniform(300, 3000)
            else:
                amount = random.uniform(500, 18000)

            add_transaction(
                choose_normal(exclude=account_ref),
                account_ref,
                amount,
                random_time(15, 29)
            )


# ==================================================
# FUTURE SUSPICIOUS SCENARIOS
# NOVEMBER 16–30
# ==================================================

for account_ref, scenario in scenario_by_account.items():

    # ------------------------------------------------
    # 1. COLLECTION
    # ------------------------------------------------

    if scenario == "COLLECTION":

        start = random_time(16, 27)

        for _ in range(random.randint(8, 16)):

            add_transaction(
                choose_normal(),
                account_ref,
                random.uniform(1500, 18000),
                start + timedelta(
                    minutes=random.randint(0, 1200)
                )
            )

        for _ in range(random.randint(1, 4)):

            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(10000, 45000),
                start + timedelta(
                    hours=random.randint(2, 30)
                )
            )

    # ------------------------------------------------
    # 2. RAPID PASS-THROUGH
    # ------------------------------------------------

    elif scenario == "RAPID_PASS_THROUGH":

        start = random_time(16, 26)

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

            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                amount * random.uniform(0.75, 0.98),
                incoming_time + timedelta(
                    minutes=random.randint(5, 45)
                )
            )

    # ------------------------------------------------
    # 3. LAYERED MOVEMENT
    # ------------------------------------------------

    elif scenario == "LAYERED_MOVEMENT":

        start = random_time(16, 26)

        intermediate_accounts = random.sample(
            normal_refs,
            3
        )

        for _ in range(random.randint(3, 7)):

            amount = random.uniform(5000, 25000)

            first_hop = random.choice(
                intermediate_accounts
            )

            second_hop = random.choice([
                ref for ref in intermediate_accounts
                if ref != first_hop
            ])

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
                event_time + timedelta(
                    minutes=random.randint(10, 90)
                )
            )

            add_transaction(
                first_hop,
                second_hop,
                amount * random.uniform(0.70, 0.90),
                event_time + timedelta(
                    hours=random.randint(2, 8)
                )
            )

    # ------------------------------------------------
    # 4. DORMANT REACTIVATION
    # ------------------------------------------------

    elif scenario == "DORMANT_REACTIVATION":

        reactivation_time = random_time(22, 27)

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

    # ------------------------------------------------
    # 5. REPEATED AMOUNT PATTERN
    # ------------------------------------------------

    elif scenario == "REPEATED_AMOUNT_PATTERN":

        start = random_time(16, 26)

        repeated_amount = random.uniform(
            9000,
            9900
        )

        for _ in range(random.randint(8, 15)):

            amount = (
                repeated_amount
                + random.uniform(-40, 40)
            )

            add_transaction(
                choose_normal(),
                account_ref,
                amount,
                start + timedelta(
                    minutes=random.randint(0, 1000)
                )
            )

        for _ in range(random.randint(2, 4)):

            add_transaction(
                account_ref,
                choose_normal(exclude=account_ref),
                random.uniform(15000, 40000),
                start + timedelta(
                    hours=random.randint(2, 30)
                )
            )


# ==================================================
# DATAFRAME CREATION
# ==================================================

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


# ==================================================
# SAVE DATASETS
# ==================================================

accounts_path = OUTPUT_DIR / "accounts_v3.csv"
transactions_path = OUTPUT_DIR / "transactions_v3.csv"
labels_path = OUTPUT_DIR / "account_labels_v3.csv"

accounts_df.to_csv(accounts_path, index=False)
transactions_df.to_csv(transactions_path, index=False)
labels_df.to_csv(labels_path, index=False)


# ==================================================
# VALIDATION
# ==================================================

print("\nMULEGUARD 360 — SYNTHETIC V3")
print("=" * 60)

print("Random seed:", SEED)
print("Accounts:", len(accounts_df))
print("Transactions:", len(transactions_df))
print("Labels:", len(labels_df))

print("\nTarget distribution:")
print(labels_df["synthetic_label"].value_counts())

print("\nScenario distribution:")
print(labels_df["scenario_type"].value_counts())

print("\nAccount profile distribution:")
print(pd.Series(profile_by_account).value_counts())

print("\nTransaction date range:")
print(transactions_df["occurred_at"].min())
print(transactions_df["occurred_at"].max())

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

print("Unknown senders:", len(unknown_senders))
print("Unknown receivers:", len(unknown_receivers))

print(
    "Non-positive amounts:",
    (transactions_df["amount"] <= 0).sum()
)

print(
    "Transactions before cutoff:",
    (
        pd.to_datetime(
            transactions_df["occurred_at"],
            utc=True
        ) <= CUTOFF_DATE
    ).sum()
)

print(
    "Transactions after cutoff:",
    (
        pd.to_datetime(
            transactions_df["occurred_at"],
            utc=True
        ) > CUTOFF_DATE
    ).sum()
)

print("\nSaved files:")
print(accounts_path)
print(transactions_path)
print(labels_path)

print("\nSynthetic v3 generation completed.")
