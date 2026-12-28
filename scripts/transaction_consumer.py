import json

from datetime import datetime
from decimal import Decimal

from kafka import KafkaConsumer
from psycopg.types.json import Jsonb

from muleguard.database.connection import get_connection


BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC_NAME = "financial_transactions"


def validate_transaction(event):

    required_fields = [
        "external_transaction_ref",
        "sender_account_ref",
        "receiver_account_ref",
        "amount",
        "currency",
        "transaction_type",
        "transaction_status",
        "occurred_at"
    ]

    for field in required_fields:
        if field not in event:
            raise ValueError(f"Missing field: {field}")

    amount = Decimal(str(event["amount"]))

    if amount <= 0:
        raise ValueError("Transaction amount must be positive")

    if event["sender_account_ref"] == event["receiver_account_ref"]:
        raise ValueError("Sender and receiver cannot be the same")


def save_transaction(event):

    validate_transaction(event)

    occurred_at = datetime.fromisoformat(event["occurred_at"])

    with get_connection() as conn:

        with conn.cursor() as cur:

            # Find sender account
            cur.execute(
                """
                SELECT account_id
                FROM accounts
                WHERE account_ref = %s;
                """,
                (event["sender_account_ref"],)
            )

            sender = cur.fetchone()

            if sender is None:
                raise ValueError("Sender account does not exist")

            # Find receiver account
            cur.execute(
                """
                SELECT account_id
                FROM accounts
                WHERE account_ref = %s;
                """,
                (event["receiver_account_ref"],)
            )

            receiver = cur.fetchone()

            if receiver is None:
                raise ValueError("Receiver account does not exist")

            # Insert transaction
            cur.execute(
                """
                INSERT INTO transactions (
                    external_transaction_ref,
                    sender_account_id,
                    receiver_account_id,
                    amount,
                    currency,
                    transaction_type,
                    channel,
                    transaction_status,
                    occurred_at,
                    metadata
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s
                )
                ON CONFLICT (external_transaction_ref)
                DO NOTHING
                RETURNING transaction_id;
                """,
                (
                    event["external_transaction_ref"],
                    sender[0],
                    receiver[0],
                    Decimal(str(event["amount"])),
                    event["currency"],
                    event["transaction_type"],
                    event.get("channel"),
                    event["transaction_status"],
                    occurred_at,
                    Jsonb(event.get("metadata", {}))
                )
            )

            result = cur.fetchone()

            if result is None:
                return False

            return True


def main():

    consumer = KafkaConsumer(
        TOPIC_NAME,

        bootstrap_servers=BOOTSTRAP_SERVERS,

        group_id="muleguard-db-writer",

        auto_offset_reset="earliest",

        enable_auto_commit=False,

        value_deserializer=lambda value: json.loads(value.decode("utf-8"))
    )

    print("MuleGuard Kafka Consumer Started")
    print("Waiting for financial transactions...\n")

    try:

        for message in consumer:

            event = message.value

            inserted = save_transaction(event)

            # Commit the Kafka offset only after the database
            # transaction has committed successfully.
            consumer.commit()

            if inserted:
                print(
                    f"Transaction stored: "
                    f"{event['external_transaction_ref']} | "
                    f"Amount: ₹{event['amount']}"
                )
            else:
                print(
                    f"Duplicate transaction ignored: "
                    f"{event['external_transaction_ref']}"
                )

    except KeyboardInterrupt:
        print("\nConsumer stopped by user")

    finally:
        consumer.close()


if __name__ == "__main__":
    main()
