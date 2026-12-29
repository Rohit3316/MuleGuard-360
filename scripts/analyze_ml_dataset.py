from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/ml/mule_account_ml_dataset.csv"

OUTPUT_DIR = ROOT / "data/processed/ml/eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

print("\nDATASET INFORMATION")
print("-------------------")
print("Shape:", df.shape)
print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["synthetic_label"].value_counts())

print("\nClass distribution (%):")
print(
    df["synthetic_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nNumerical feature summary:")
print(df.describe().round(3).T)

# Target distribution
df["synthetic_label"].value_counts().sort_index().plot(
    kind="bar",
    xlabel="Synthetic label (0=Normal, 1=Simulated mule)",
    ylabel="Account count",
    title="Synthetic Account Label Distribution",
)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "target_distribution.png",
    dpi=200,
)
plt.close()

# Compare selected features by synthetic label
selected_features = [
    "incoming_transaction_count",
    "outgoing_transaction_count",
    "pass_through_ratio",
    "fast_pass_through_ratio",
    "average_holding_minutes",
    "risk_score",
]

comparison = df.groupby("synthetic_label")[
    selected_features
].mean().round(3)

print("\nFEATURE MEANS BY TARGET")
print("-----------------------")
print(comparison)

comparison.to_csv(
    OUTPUT_DIR / "feature_comparison_by_label.csv"
)

print("\nEDA completed successfully!")
