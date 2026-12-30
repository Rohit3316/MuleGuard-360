
import pandas as pd
from pathlib import Path

BASE = Path("data/processed/v3_1/rule_detection")

alerts = pd.read_csv(BASE / "rule_alerts_v3_1.csv")

labels = pd.read_csv(
    "data/synthetic/v3_1/account_labels_v3.csv"
)

# Account-level rule mapping
account_rules = (
    alerts.groupby("account_ref")["rule_name"]
    .agg(lambda x: sorted(set(x)))
    .reset_index()
    .rename(columns={"rule_name": "triggered_rules"})
)

account_rules["rule_count"] = (
    account_rules["triggered_rules"].str.len()
)

evaluation = labels.merge(
    account_rules,
    on="account_ref",
    how="left",
)

evaluation["triggered_rules"] = (
    evaluation["triggered_rules"]
    .apply(lambda x: x if isinstance(x, list) else [])
)

evaluation["predicted"] = (
    evaluation["rule_count"].fillna(0) > 0
).astype(int)

# --------------------------------------------------
# 1. PER-RULE EVALUATION
# --------------------------------------------------

print("\nPER-RULE ACCOUNT-LEVEL EVALUATION")
print("=" * 85)

for rule in sorted(alerts["rule_name"].unique()):

    detected = set(
        alerts.loc[
            alerts["rule_name"] == rule,
            "account_ref"
        ]
    )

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

    tp = len(detected & actual)
    fp = len(detected & normal)
    fn = len(actual - detected)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{rule}")
    print(f"Alerted accounts : {len(detected)}")
    print(f"TP               : {tp}")
    print(f"FP               : {fp}")
    print(f"FN               : {fn}")
    print(f"Precision        : {precision:.4f}")
    print(f"Recall           : {recall:.4f}")
    print(f"F1               : {f1:.4f}")

# --------------------------------------------------
# 2. SCENARIO-WISE RECALL
# --------------------------------------------------

print("\n\nSCENARIO-WISE DETECTION")
print("=" * 85)

suspicious = evaluation[
    evaluation["synthetic_label"] == 1
]

scenario_report = (
    suspicious.groupby("scenario_type")
    .agg(
        total_accounts=("account_ref", "count"),
        detected_accounts=("predicted", "sum"),
    )
)

scenario_report["missed_accounts"] = (
    scenario_report["total_accounts"]
    - scenario_report["detected_accounts"]
)

scenario_report["recall"] = (
    scenario_report["detected_accounts"]
    / scenario_report["total_accounts"]
)

print(scenario_report.to_string())

# --------------------------------------------------
# 3. FALSE POSITIVE ACCOUNTS
# --------------------------------------------------

print("\n\nFALSE POSITIVE ACCOUNTS")
print("=" * 85)

false_positives = evaluation[
    (evaluation["synthetic_label"] == 0)
    & (evaluation["predicted"] == 1)
].copy()

print("False positive count:", len(false_positives))

if not false_positives.empty:

    print(
        false_positives[
            [
                "account_ref",
                "scenario_type",
                "triggered_rules",
                "rule_count",
            ]
        ].to_string(index=False)
    )

# --------------------------------------------------
# 4. FALSE NEGATIVE ACCOUNTS
# --------------------------------------------------

print("\n\nMISSED SUSPICIOUS ACCOUNTS")
print("=" * 85)

false_negatives = evaluation[
    (evaluation["synthetic_label"] == 1)
    & (evaluation["predicted"] == 0)
]

print(
    false_negatives[
        ["account_ref", "scenario_type"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 5. MULTIPLE RULE OVERLAP
# --------------------------------------------------

print("\n\nRULE OVERLAP")
print("=" * 85)

print(
    evaluation["rule_count"]
    .fillna(0)
    .value_counts()
    .sort_index()
    .rename_axis("number_of_rules")
    .to_string()
)

# --------------------------------------------------
# 6. SAVE DIAGNOSTICS
# --------------------------------------------------

BASE.mkdir(parents=True, exist_ok=True)

evaluation.to_csv(
    BASE / "account_level_diagnostics_v3_1.csv",
    index=False,
)

print("\nSaved:")
print(BASE / "account_level_diagnostics_v3_1.csv")
