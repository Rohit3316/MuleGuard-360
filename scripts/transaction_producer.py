import json
import random
import uuid

from datetime import datetime, timezone

from kafka import KafkaProducer


BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC_NAME = "financial_transactions"


def create_transaction():

    sender = "MG-ACC-1001"
    receiver = "MG-ACC-1002"

    return {
        "external_transaction_ref": f"TXN-{uuid.uuid4().hex[:12].upper()}",

        "sender_account_ref": sender,

        "receiver_account_ref": receiver,

        "amount": (
            f"{random.randint(100, 10000)}."
            f"{random.randint(0, 99):02d}"
        ),

        "currency": "INR",

        "transaction_type": "TRANSFER",

        "channel": random.choice([
            "MOBILE",
            "UPI",
            "INTERNET_BANKING"
        ]),

        "transaction_status": "SUCCESS",

        "occurred_at": datetime.now(timezone.utc).isoformat(),

        "metadata": {
            "source": "synthetic_generator",
            "project": "MuleGuard 360"
        }
    }


def main():

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,

        key_serializer=lambda key: key.encode("utf-8"),

        value_serializer=lambda value: json.dumps(value).encode("utf-8"),

        acks="all",

        retries=5
    )

    try:
        print("MuleGuard Kafka Producer Started")

        for i in range(5):

            transaction = create_transaction()

            future = producer.send(
                TOPIC_NAME,
                key=transaction["external_transaction_ref"],
                value=transaction
            )

            metadata = future.get(timeout=10)

            print(
                f"Published transaction {i + 1}: "
                f"{transaction['external_transaction_ref']} | "
                f"Amount: ₹{transaction['amount']} | "
                f"Partition: {metadata.partition} | "
                f"Offset: {metadata.offset}"
            )

        producer.flush()

        print("\nAll transactions published successfully!")

    finally:
        producer.close()


if __name__ == "__main__":
    main()
