
from pathlib import Path
from pyspark.sql.functions import coalesce, lit
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    sum as spark_sum,
    avg,
    to_date,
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

INPUT_PATH = PROJECT_ROOT / "data/raw/transactions.csv"
CLEAN_OUTPUT = PROJECT_ROOT / "data/processed/transactions_clean"
SUMMARY_OUTPUT = PROJECT_ROOT / "data/processed/daily_transaction_summary"
QUARANTINE_OUTPUT = PROJECT_ROOT / "data/quarantine/invalid_transactions"


def main():
    spark = (
        SparkSession.builder
        .appName("MuleGuard360-Transaction-Batch")
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    schema = StructType([
        StructField("external_transaction_ref", StringType(), True),
        StructField("amount", DecimalType(18, 2), True),
        StructField("currency", StringType(), True),
        StructField("transaction_type", StringType(), True),
        StructField("channel", StringType(), True),
        StructField("transaction_status", StringType(), True),
        StructField("occurred_at", TimestampType(), True),
    ])

    try:
        print("\n1. Reading transaction data")

        df = (
            spark.read
            .option("header", True)
            .schema(schema)
            .csv(str(INPUT_PATH))
        )

        print("Input records:", df.count())
        df.printSchema()
        df.show(10, truncate=False)

        print("\n2. Separating valid and invalid records")

        valid_condition = (
            col("external_transaction_ref").isNotNull()
            & (col("amount") > 0)
            & col("currency").isNotNull()
            & col("transaction_type").isNotNull()
            & col("transaction_status").isNotNull()
            & col("occurred_at").isNotNull()
        )

        valid_df = df.filter(valid_condition)
        # invalid_df = df.filter(~valid_condition)
        invalid_df = df.filter(~coalesce(valid_condition, lit(False)))
        print("Valid records:", valid_df.count())
        print("Invalid records:", invalid_df.count())

        print("\n3. Cleaning valid records")

        clean_df = (
            valid_df
            .dropDuplicates(["external_transaction_ref"])
            .withColumn(
                "transaction_date",
                to_date(col("occurred_at"))
            )
            .withColumn(
                "high_value_flag",
                when(col("amount") >= 50000, 1).otherwise(0)
            )
        )

        print("Cleaned transaction data:")
        clean_df.show(10, truncate=False)

        print("\n4. Generating daily transaction analytics")

        daily_summary = (
            clean_df
            .filter(col("transaction_status") == "SUCCESS")
            .groupBy("transaction_date", "currency")
            .agg(
                count("*").alias("transaction_count"),
                spark_sum("amount").alias("total_amount"),
                avg("amount").alias("average_amount"),
            )
        )

        daily_summary.show(20, truncate=False)

        print("\n5. Saving results as Parquet")

        (
            clean_df.write
            .mode("overwrite")
            .parquet(str(CLEAN_OUTPUT))
        )

        (
            daily_summary.write
            .mode("overwrite")
            .parquet(str(SUMMARY_OUTPUT))
        )

        (
            invalid_df.write
            .mode("overwrite")
            .parquet(str(QUARANTINE_OUTPUT))
        )

        print("\nMuleGuard 360 batch processing completed!")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
