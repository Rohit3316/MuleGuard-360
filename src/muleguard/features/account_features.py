
from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    avg,
    col,
    count,
    countDistinct,
    expr,
    lit,
    max as spark_max,
    sum as spark_sum,
    unix_timestamp,
    when,
)
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DecimalType,
    TimestampType,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = PROJECT_ROOT / "data/raw/account_transactions.csv"

FEATURE_OUTPUT = PROJECT_ROOT / "data/processed/account_features"
VELOCITY_OUTPUT = PROJECT_ROOT / "data/processed/transaction_velocity"
PASS_THROUGH_OUTPUT = PROJECT_ROOT / "data/processed/rapid_fund_movement"


def main():

    spark = (
        SparkSession.builder
        .appName("MuleGuard360-Account-Feature-Engineering")
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    schema = StructType([
        StructField("external_transaction_ref", StringType(), True),
        StructField("sender_account_ref", StringType(), True),
        StructField("receiver_account_ref", StringType(), True),
        StructField("amount", DecimalType(18, 2), True),
        StructField("currency", StringType(), True),
        StructField("transaction_status", StringType(), True),
        StructField("occurred_at", TimestampType(), True),
    ])

    try:
        # 1. Read transaction data
        transactions = (
            spark.read
            .option("header", True)
            .schema(schema)
            .csv(str(INPUT_PATH))
        )

        print("\nTotal transactions:", transactions.count())

        transactions = transactions.filter(
            (col("amount") > 0)
            & col("sender_account_ref").isNotNull()
            & col("receiver_account_ref").isNotNull()
            & col("occurred_at").isNotNull()
        )

        # 2. Create incoming transaction events
        incoming = transactions.select(
            col("receiver_account_ref").alias("account_ref"),
            col("sender_account_ref").alias("counterparty_ref"),
            col("external_transaction_ref"),
            col("amount"),
            col("occurred_at"),
            lit("INCOMING").alias("direction"),
        )

        # 3. Create outgoing transaction events
        outgoing = transactions.select(
            col("sender_account_ref").alias("account_ref"),
            col("receiver_account_ref").alias("counterparty_ref"),
            col("external_transaction_ref"),
            col("amount"),
            col("occurred_at"),
            lit("OUTGOING").alias("direction"),
        )

        # Combine both event types
        events = incoming.unionByName(outgoing)

        print("\nAccount transaction events:")
        events.orderBy("account_ref", "occurred_at").show(
            20, truncate=False
        )

        # 4. Calculate transaction velocity
        # Window covers the current event and previous 24 hours.
        velocity_window = (
            Window
            .partitionBy("account_ref")
            .orderBy(unix_timestamp("occurred_at"))
            .rangeBetween(-86400, 0)
        )

        velocity = events.withColumn(
            "transactions_in_24h",
            count("*").over(velocity_window)
        )

        print("\nTransaction velocity:")
        velocity.orderBy(
            "account_ref", "occurred_at"
        ).show(20, truncate=False)

        # 5. Generate account-level features
        account_features = (
            events
            .groupBy("account_ref")
            .agg(
                count("*").alias("total_transaction_events"),

                spark_sum(
                    when(
                        col("direction") == "INCOMING",
                        col("amount")
                    ).otherwise(lit(0))
                ).alias("total_incoming_amount"),

                spark_sum(
                    when(
                        col("direction") == "OUTGOING",
                        col("amount")
                    ).otherwise(lit(0))
                ).alias("total_outgoing_amount"),

                count(
                    when(
                        col("direction") == "INCOMING", 1
                    )
                ).alias("incoming_transaction_count"),

                count(
                    when(
                        col("direction") == "OUTGOING", 1
                    )
                ).alias("outgoing_transaction_count"),

                countDistinct("counterparty_ref").alias(
                    "unique_counterparty_count"
                ),

                avg("amount").alias("average_transaction_amount"),
            )
        )

        # Maximum rolling 24-hour transaction count per account
        max_velocity = (
            velocity
            .groupBy("account_ref")
            .agg(
                spark_max("transactions_in_24h").alias(
                    "max_transactions_in_24h"
                )
            )
        )

        account_features = (
            account_features
            .join(max_velocity, on="account_ref", how="left")
            .withColumn(
                "net_flow",
                col("total_incoming_amount")
                - col("total_outgoing_amount")
            )
        )

        print("\nAccount-level features:")
        account_features.show(truncate=False)

        # 6. Detect possible rapid onward fund movement
        # An incoming transfer followed by an outgoing transfer
        # from the same account within 24 hours.
        incoming_alias = incoming.alias("i")
        outgoing_alias = outgoing.alias("o")

        rapid_movement = (
            incoming_alias
            .join(
                outgoing_alias,
                (
                    col("i.account_ref") == col("o.account_ref")
                )
                & (
                    col("o.occurred_at") > col("i.occurred_at")
                )
                & (
                    col("o.occurred_at")
                    <= col("i.occurred_at") + expr("INTERVAL 24 HOURS")
                ),
                "inner",
            )
            .select(
                col("i.account_ref").alias("intermediary_account"),
                col("i.external_transaction_ref").alias(
                    "incoming_transaction_ref"
                ),
                col("o.external_transaction_ref").alias(
                    "outgoing_transaction_ref"
                ),
                col("i.amount").alias("incoming_amount"),
                col("o.amount").alias("outgoing_amount"),
                (
                    unix_timestamp(col("o.occurred_at"))
                    - unix_timestamp(col("i.occurred_at"))
                ).alias("time_difference_seconds"),
            )
            .withColumn(
                "outgoing_to_incoming_ratio",
                col("outgoing_amount") / col("incoming_amount")
            )
        )

        print("\nPossible rapid fund movement:")
        rapid_movement.show(20, truncate=False)

        # 7. Save feature datasets
        account_features.write.mode("overwrite").parquet(
            str(FEATURE_OUTPUT)
        )

        velocity.write.mode("overwrite").parquet(
            str(VELOCITY_OUTPUT)
        )

        rapid_movement.write.mode("overwrite").parquet(
            str(PASS_THROUGH_OUTPUT)
        )

        print("\nDay 5 feature engineering completed successfully!")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
