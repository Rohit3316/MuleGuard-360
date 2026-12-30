from pathlib import Path
import json

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

LABEL_PATH = (
    BASE_DIR / "data/synthetic/v3_1/account_labels_v3.csv"
)

V1_ALERT_PATH = (
    BASE_DIR
    / "data/processed/v3_1/rule_detection/rule_alerts_v3_1.csv"
)

V2_ALERT_PATH = (
    BASE_DIR
    / "data/processed/v3_1/rule_detection_v2/rule_alerts_v3_1.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/v3_1/rule_detection_comparison"
)

SCENARIO_RULES = {
    "COLLECTION": "COLLECTION",
    "RAPID_PASS_THROUGH": "RAPID_PASS_THROUGH",
    "LAYERED_MOVEMENT": "LAYERED_MOVEMENT",
    "DORMANT_REACTIVATION": "DORMANT_REACTIVATION",
    "REPEATED_AMOUNT_PATTERN": "REPEATED_AMOUNT_PATTERN",
}


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = set(actual)
    predicted = set(predicted)

    tp = len(actual & predicted)
    fp = len(predicted - actual)
    fn = len(actual - predicted)
    tn = TOTAL_ACCOUNTS - tp - fp - fn

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    accuracy = (
        (tp + tn) / TOTAL_ACCOUNTS
        if TOTAL_ACCOUNTS
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def load_alerts(path, version):

    if not path.exists():
        raise FileNotFoundError(
            f"{version} alert file not found: {path}"
        )

    alerts = pd.read_csv(path)

    required = {"account_ref", "rule_name"}

    missing = required - set(alerts.columns)

    if missing:
        raise ValueError(
            f"{version} alert file missing columns: {missing}"
        )

    alerts = alerts.copy()

    alerts["account_ref"] = (
        alerts["account_ref"].astype(str)
    )

    alerts["rule_name"] = (
        alerts["rule_name"].astype(str)
    )

    return alerts


# ============================================================
# LOAD AND VALIDATE INPUTS
# ============================================================

print("\nLoading synthetic labels...")

labels = pd.read_csv(LABEL_PATH)

required_label_columns = {
    "account_ref",
    "synthetic_label",
    "scenario_type",
}

missing = required_label_columns - set(labels.columns)

if missing:
    raise ValueError(
        f"Label file missing columns: {missing}"
    )

labels = labels.copy()

labels["account_ref"] = labels["account_ref"].astype(str)
labels["synthetic_label"] = labels["synthetic_label"].astype(int)
labels["scenario_type"] = labels["scenario_type"].astype(str)

if labels["account_ref"].duplicated().any():
    raise ValueError("Duplicate account IDs found in labels.")

TOTAL_ACCOUNTS = len(labels)

ALL_ACCOUNTS = set(labels["account_ref"])

POSITIVE_ACCOUNTS = set(
    labels.loc[
        labels["synthetic_label"] == 1,
        "account_ref"
    ]
)

NEGATIVE_ACCOUNTS = set(
    labels.loc[
        labels["synthetic_label"] == 0,
        "account_ref"
    ]
)

print(f"Total accounts: {TOTAL_ACCOUNTS}")
print(f"Normal accounts: {len(NEGATIVE_ACCOUNTS)}")
print(f"Suspicious accounts: {len(POSITIVE_ACCOUNTS)}")

v1 = load_alerts(V1_ALERT_PATH, "V1")
v2 = load_alerts(V2_ALERT_PATH, "V2")

for version, alerts in [("V1", v1), ("V2", v2)]:

    unknown = set(alerts["account_ref"]) - ALL_ACCOUNTS

    if unknown:
        raise ValueError(
            f"{version} contains unknown accounts: "
            f"{sorted(unknown)[:10]}"
        )

    print(
        f"{version}: {len(alerts)} alert records, "
        f"{alerts['account_ref'].nunique()} unique accounts"
    )


# ============================================================
# OVERALL ACCOUNT-LEVEL METRICS
# ============================================================

def get_alerted_accounts(alerts):

    return set(alerts["account_ref"])


overall_rows = []
version_data = {}

for version, alerts in [("V1", v1), ("V2", v2)]:

    predicted = get_alerted_accounts(alerts)

    metrics = calculate_metrics(
        POSITIVE_ACCOUNTS,
        predicted
    )

    metrics["version"] = version
    metrics["alert_records"] = len(alerts)
    metrics["unique_alerted_accounts"] = len(predicted)

    overall_rows.append(metrics)

    version_data[version] = {
        "alerts": alerts,
        "predicted": predicted,
        "metrics": metrics,
    }

overall_df = pd.DataFrame(overall_rows)

overall_df = overall_df[
    [
        "version",
        "alert_records",
        "unique_alerted_accounts",
        "TP",
        "FP",
        "FN",
        "TN",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]
]


# ============================================================
# PER-RULE METRICS
# ============================================================

all_rules = sorted(
    set(v1["rule_name"]) | set(v2["rule_name"])
)

per_rule_rows = []

for version, alerts in [("V1", v1), ("V2", v2)]:

    for rule in all_rules:

        rule_alerts = alerts[
            alerts["rule_name"] == rule
        ]

        predicted = set(rule_alerts["account_ref"])

        metrics = calculate_metrics(
            POSITIVE_ACCOUNTS,
            predicted
        )

        per_rule_rows.append({
            "version": version,
            "rule_name": rule,
            "alert_records": len(rule_alerts),
            "unique_alerted_accounts": len(predicted),
            **metrics,
        })

per_rule_df = pd.DataFrame(per_rule_rows)


# ============================================================
# SCENARIO-SPECIFIC DETECTION
# ============================================================

scenario_rows = []

for version, alerts in [("V1", v1), ("V2", v2)]:

    all_alerted = set(alerts["account_ref"])

    for scenario, intended_rule in SCENARIO_RULES.items():

        scenario_accounts = set(
            labels.loc[
                labels["scenario_type"] == scenario,
                "account_ref"
            ]
        )

        intended_alerted = set(
            alerts.loc[
                alerts["rule_name"] == intended_rule,
                "account_ref"
            ]
        )

        intended_detected = (
            scenario_accounts & intended_alerted
        )

        any_rule_detected = (
            scenario_accounts & all_alerted
        )

        scenario_rows.append({
            "version": version,
            "scenario": scenario,
            "total_accounts": len(scenario_accounts),
            "detected_by_intended_rule": len(intended_detected),
            "intended_rule_recall": (
                len(intended_detected) / len(scenario_accounts)
                if scenario_accounts else 0.0
            ),
            "detected_by_any_rule": len(any_rule_detected),
            "any_rule_recall": (
                len(any_rule_detected) / len(scenario_accounts)
                if scenario_accounts else 0.0
            ),
        })

scenario_df = pd.DataFrame(scenario_rows)


# ============================================================
# FALSE POSITIVES AND FALSE NEGATIVES
# ============================================================

error_frames = []

for version, alerts in [("V1", v1), ("V2", v2)]:

    predicted = set(alerts["account_ref"])

    false_positives = predicted - POSITIVE_ACCOUNTS
    false_negatives = POSITIVE_ACCOUNTS - predicted

    rules_by_account = (
        alerts.groupby("account_ref")["rule_name"]
        .apply(lambda values: ", ".join(sorted(set(values))))
        .to_dict()
    )

    for account in sorted(false_positives):

        scenario = labels.loc[
            labels["account_ref"] == account,
            "scenario_type"
        ].iloc[0]

        error_frames.append({
            "version": version,
            "error_type": "FALSE_POSITIVE",
            "account_ref": account,
            "scenario_type": scenario,
            "triggered_rules": rules_by_account.get(account, ""),
        })

    for account in sorted(false_negatives):

        scenario = labels.loc[
            labels["account_ref"] == account,
            "scenario_type"
        ].iloc[0]

        error_frames.append({
            "version": version,
            "error_type": "FALSE_NEGATIVE",
            "account_ref": account,
            "scenario_type": scenario,
            "triggered_rules": "",
        })

errors_df = pd.DataFrame(
    error_frames,
    columns=[
        "version",
        "error_type",
        "account_ref",
        "scenario_type",
        "triggered_rules",
    ]
)


# ============================================================
# RULE OVERLAP
# ============================================================

overlap_rows = []

for version, alerts in [("V1", v1), ("V2", v2)]:

    rules_per_account = (
        alerts.groupby("account_ref")["rule_name"]
        .nunique()
        .to_dict()
    )

    for count in range(0, len(all_rules) + 1):

        account_count = sum(
            rules_per_account.get(account, 0) == count
            for account in ALL_ACCOUNTS
        )

        overlap_rows.append({
            "version": version,
            "number_of_rules_triggered": count,
            "account_count": account_count,
        })

overlap_df = pd.DataFrame(overlap_rows)


# ============================================================
# SAVE OUTPUTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

overall_df.to_csv(
    OUTPUT_DIR / "overall_metrics.csv",
    index=False
)

per_rule_df.to_csv(
    OUTPUT_DIR / "per_rule_metrics.csv",
    index=False
)

scenario_df.to_csv(
    OUTPUT_DIR / "scenario_detection.csv",
    index=False
)

errors_df.to_csv(
    OUTPUT_DIR / "false_positive_false_negative_accounts.csv",
    index=False
)

overlap_df.to_csv(
    OUTPUT_DIR / "rule_overlap.csv",
    index=False
)


# ============================================================
# JSON SUMMARY
# ============================================================

summary = {
    "dataset": {
        "total_accounts": TOTAL_ACCOUNTS,
        "normal_accounts": len(NEGATIVE_ACCOUNTS),
        "synthetic_positive_accounts": len(POSITIVE_ACCOUNTS),
    },
    "versions": {},
    "limitations": [
        "Evaluation uses synthetic account labels.",
        "Results do not establish real-world detection performance.",
        "Scenario-specific detection is evaluated against the intended rule.",
        "Rules may overlap and alert the same account.",
        "This is retrospective evaluation, not live streaming evaluation.",
    ],
}

for version in ["V1", "V2"]:

    summary["versions"][version] = {
        key: (
            int(value)
            if isinstance(value, (int,))
            else float(value)
            if isinstance(value, (float,))
            else value
        )
        for key, value in version_data[version]["metrics"].items()
    }

with open(
    OUTPUT_DIR / "summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# MARKDOWN REPORT
# ============================================================

def markdown_table(df):

    return df.to_markdown(
        index=False,
        floatfmt=".4f"
    )


report = []

report.append("# MuleGuard 360 — Rule Detection V1 vs V2")
report.append("")
report.append("## Dataset")
report.append("")
report.append(f"- Total accounts: {TOTAL_ACCOUNTS}")
report.append(f"- Normal accounts: {len(NEGATIVE_ACCOUNTS)}")
report.append(f"- Synthetic suspicious accounts: {len(POSITIVE_ACCOUNTS)}")
report.append("")
report.append("## Overall account-level metrics")
report.append("")
report.append(markdown_table(overall_df))
report.append("")
report.append("## Per-rule metrics")
report.append("")
report.append(markdown_table(per_rule_df))
report.append("")
report.append("## Scenario-specific detection")
report.append("")
report.append(markdown_table(scenario_df))
report.append("")
report.append("## Rule overlap")
report.append("")
report.append(markdown_table(overlap_df))
report.append("")
report.append("## False positives and false negatives")
report.append("")
report.append(markdown_table(
    errors_df.groupby(
        ["version", "error_type", "scenario_type"]
    ).size().reset_index(name="account_count")
))
report.append("")
report.append("## Limitations")
report.append("")

for limitation in summary["limitations"]:
    report.append(f"- {limitation}")

report.append("")
report.append(
    "Synthetic labels are experimental ground truth for this dataset, "
    "not verified real-world mule-account classifications."
)

with open(
    OUTPUT_DIR / "comparison_report.md",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report))


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("MULEGUARD 360 — V1 VS V2 COMPARISON")
print("=" * 75)

print("\nOVERALL METRICS")
print(overall_df.to_string(index=False))

print("\nSCENARIO-SPECIFIC DETECTION")
print(scenario_df.to_string(index=False))

print("\nRULE OVERLAP")
print(overlap_df.to_string(index=False))

print("\nOUTPUT FILES")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(f"- {path.relative_to(BASE_DIR)}")

print("\nComparison completed successfully.")
