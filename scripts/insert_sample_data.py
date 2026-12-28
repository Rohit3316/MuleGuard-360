from datetime import datetime, timezone
from decimal import Decimal

from muleguard.database.connection import get_connection


def main():

    with get_connection() as conn:
        with conn.cursor() as cur:

            # 1. Insert customers
            cur.execute("""
                INSERT INTO customers
                    (customer_ref, full_name, email)
                VALUES
                    (%s, %s, %s)
                ON CONFLICT (customer_ref)
                DO UPDATE SET full_name = EXCLUDED.full_name
                RETURNING customer_id;
            """, (
                "CUST-1001",
                "Amit Sharma",
                "amit@example.test"
            ))

            customer_1 = cur.fetchone()[0]

            cur.execute("""
                INSERT INTO customers
                    (customer_ref, full_name, email)
                VALUES
                    (%s, %s, %s)
                ON CONFLICT (customer_ref)
                DO UPDATE SET full_name = EXCLUDED.full_name
                RETURNING customer_id;
            """, (
                "CUST-1002",
                "Priya Patil",
                "priya@example.test"
            ))

            customer_2 = cur.fetchone()[0]

            # 2. Insert accounts
            cur.execute("""
                INSERT INTO accounts
                    (customer_id, account_ref, account_type)
                VALUES (%s, %s, %s)
                ON CONFLICT (account_ref)
                DO UPDATE SET account_ref = EXCLUDED.account_ref
                RETURNING account_id;
            """, (
                customer_1,
                "MG-ACC-1001",
                "SAVINGS"
            ))

            sender_account = cur.fetchone()[0]

            cur.execute("""
                INSERT INTO accounts
                    (customer_id, account_ref, account_type)
                VALUES (%s, %s, %s)
                ON CONFLICT (account_ref)
                DO UPDATE SET account_ref = EXCLUDED.account_ref
                RETURNING account_id;
            """, (
                customer_2,
                "MG-ACC-1002",
                "SAVINGS"
            ))

            receiver_account = cur.fetchone()[0]

            # 3. Insert transaction
            cur.execute("""
                INSERT INTO transactions (
                    external_transaction_ref,
                    sender_account_id,
                    receiver_account_id,
                    amount,
                    currency,
                    transaction_type,
                    channel,
                    occurred_at,
                    metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (external_transaction_ref)
                DO NOTHING;
            """, (
                "TXN-100001",
                sender_account,
                receiver_account,
                Decimal("2500.00"),
                "INR",
                "TRANSFER",
                "MOBILE",
                datetime.now(timezone.utc),
                '{"source": "synthetic_demo"}'
            ))

            print("Sample data inserted successfully!")

            # 4. Retrieve transaction information
            cur.execute("""
                SELECT
                    t.external_transaction_ref,
                    sender.account_ref AS sender,
                    receiver.account_ref AS receiver,
                    t.amount,
                    t.currency,
                    t.transaction_type,
                    t.occurred_at
                FROM transactions t
                JOIN accounts sender
                    ON t.sender_account_id = sender.account_id
                JOIN accounts receiver
                    ON t.receiver_account_id = receiver.account_id
                WHERE t.external_transaction_ref = %s;
            """, ("TXN-100001",))

            result = cur.fetchone()

            print("\nTransaction Details:")
            print("--------------------")

            for column, value in zip(
                ["Reference", "Sender", "Receiver", "Amount",
                 "Currency", "Type", "Timestamp"],
                result
            ):
                print(f"{column}: {value}")


if __name__ == "__main__":
    main()
