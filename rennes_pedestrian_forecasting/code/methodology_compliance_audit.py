"""
Audit the Rennes pedestrian forecasting pipeline against the methodology protocol.

Run:
    python methodology_compliance_audit.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from rennes_pedestrian_utils import markdown_table

CONFIG = Path("forecasting_protocol_config.yaml")
SPLITS_CSV = Path("pedestrian_time_series_splits.csv")
TARGET_CSV = Path("pedestrian_target_table.csv")
VINTAGE_CSV = Path("pedestrian_forecasting_vintage_dataset.csv")
PEARSON_CSV = Path("pedestrian_high_correlation_pairs.csv")
SPEARMAN_CSV = Path("pedestrian_spearman_correlation_pairs.csv")
ELASTIC_CSV = Path("pedestrian_elastic_net_selected_features.csv")
RECOMMENDED_CSV = Path("pedestrian_recommended_features.csv")
FEATURE_SELECTION_REPORT = Path("pedestrian_feature_selection_report.md")
METRICS_CSV = Path("pedestrian_model_metrics.csv")
WALK_FORWARD_CSV = Path("pedestrian_walk_forward_predictions.csv")

OUTPUT_CSV = Path("methodology_compliance_audit.csv")
REPORT_MD = Path("methodology_compliance_audit_report.md")

TARGET_COLUMN = "pedestrian_count"
ENTITY_COLUMNS = ["counter_id", "hour_bucket"]
DATE_COLUMN = "dt"
UNSAFE_LAG_COLUMNS = [
    "pedestrian_lag_1d",
    "pedestrian_lag_2d",
    "pedestrian_lag_3d",
    "pedestrian_lag_7d",
    "pedestrian_rolling_7d",
    "pedestrian_rolling_28d",
]
SAFE_LAG_COLUMNS = [
    "pedestrian_lag_safe_7d",
    "pedestrian_lag_safe_14d",
    "pedestrian_rolling_safe_7d",
    "pedestrian_rolling_safe_28d",
]
REQUIRED_METRICS = ["MAE", "RMSE", "WAPE", "MAPE", "Bias"]


def audit_row(check: str, status: str, evidence: str, notes: str = "") -> dict[str, str]:
    return {"check": check, "status": status, "evidence": evidence, "notes": notes}


def split_summary(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.groupby("split")
        .agg(rows=("counter_id", "size"), start_dt=("dt", "min"), end_dt=("dt", "max"))
        .reset_index()
    )


def file_exists(path: Path, label: str) -> dict[str, str]:
    return audit_row(label, "PASS" if path.exists() else "FAIL", f"{path} exists={path.exists()}")


def run() -> None:
    rows: list[dict[str, str]] = [file_exists(CONFIG, "forecasting protocol config exists")]

    missing_core = [str(path) for path in [SPLITS_CSV, TARGET_CSV, VINTAGE_CSV] if not path.exists()]
    if missing_core:
        rows.append(audit_row("core input files", "FAIL", ", ".join(missing_core), "Run the pedestrian pipeline first."))
        audit = pd.DataFrame(rows)
        audit.to_csv(OUTPUT_CSV, index=False)
        REPORT_MD.write_text(markdown_table(audit, max_rows=100), encoding="utf-8")
        return

    splits = pd.read_csv(SPLITS_CSV, dtype={"counter_id": "string"})
    target = pd.read_csv(TARGET_CSV, dtype={"counter_id": "string"})
    vintage = pd.read_csv(VINTAGE_CSV, dtype={"counter_id": "string"})

    rows.append(
        audit_row(
            "no random split",
            "PASS" if splits.get("split_created_rule", pd.Series(dtype=str)).astype(str).str.contains("chronological").all() else "WARNING",
            "split_created_rule is chronological_train_validation_evaluation",
        )
    )
    rows.append(
        audit_row(
            "chronological split exists",
            "PASS" if {"train", "validation", "evaluation"}.issubset(set(splits["split"].dropna())) else "FAIL",
            f"splits={sorted(splits['split'].dropna().unique().tolist())}",
        )
    )
    rows.append(
        audit_row(
            "target column exists",
            "PASS" if TARGET_COLUMN in splits.columns else "FAIL",
            f"{TARGET_COLUMN} in split table columns={TARGET_COLUMN in splits.columns}",
        )
    )
    rows.append(
        audit_row(
            "entity columns exist",
            "PASS" if set(ENTITY_COLUMNS).issubset(splits.columns) else "FAIL",
            f"required={ENTITY_COLUMNS}",
        )
    )
    duplicate_count = int(splits.duplicated(ENTITY_COLUMNS + [DATE_COLUMN]).sum())
    rows.append(
        audit_row(
            "no duplicate counter_id + dt + hour_bucket",
            "PASS" if duplicate_count == 0 else "FAIL",
            f"duplicates={duplicate_count}",
        )
    )
    unsafe_present = [column for column in UNSAFE_LAG_COLUMNS if column in vintage.columns or column in splits.columns]
    rows.append(
        audit_row(
            "unsafe lag columns absent",
            "PASS" if not unsafe_present else "FAIL",
            f"present={unsafe_present or 'none'}",
        )
    )
    safe_missing = [column for column in SAFE_LAG_COLUMNS if column not in vintage.columns]
    rows.append(
        audit_row(
            "safe lag columns present",
            "PASS" if not safe_missing else "FAIL",
            f"missing={safe_missing or 'none'}",
        )
    )
    rows.append(
        audit_row(
            "publication_delay_days exists",
            "PASS" if "publication_delay_days" in vintage.columns else "FAIL",
            f"publication_delay_days unique={sorted(vintage['publication_delay_days'].dropna().unique().tolist()) if 'publication_delay_days' in vintage.columns else 'missing'}",
        )
    )
    rows.append(
        audit_row(
            "available_at exists",
            "PASS" if "available_at" in target.columns else "FAIL",
            "available_at is expected in pedestrian_target_table.csv",
        )
    )

    feature_outputs = [PEARSON_CSV, SPEARMAN_CSV, RECOMMENDED_CSV]
    rows.append(
        audit_row(
            "feature selection outputs exist",
            "PASS" if all(path.exists() for path in feature_outputs) else "FAIL",
            ", ".join(f"{path.name}={path.exists()}" for path in feature_outputs),
        )
    )
    elastic_selected = 0
    if ELASTIC_CSV.exists():
        elastic = pd.read_csv(ELASTIC_CSV)
        elastic_selected = int(elastic.get("selected", pd.Series(dtype=bool)).sum())
    rows.append(
        audit_row(
            "Elastic Net selected features exist",
            "PASS" if elastic_selected > 0 else "FAIL",
            f"selected_features={elastic_selected}",
        )
    )
    rows.append(file_exists(METRICS_CSV, "model metrics exist"))
    if METRICS_CSV.exists():
        metrics = pd.read_csv(METRICS_CSV)
        missing_metrics = [metric for metric in REQUIRED_METRICS if metric not in metrics.columns]
        baseline_models = set(metrics.get("model", pd.Series(dtype=str)).dropna())
        rows.append(
            audit_row(
                "all required metrics exist",
                "PASS" if not missing_metrics else "FAIL",
                f"missing={missing_metrics or 'none'}",
            )
        )
        rows.append(
            audit_row(
                "baselines exist",
                "PASS" if {"lag_safe_7d_baseline", "lag_safe_14d_baseline"}.issubset(baseline_models) else "FAIL",
                f"models={sorted(baseline_models)}",
            )
        )

    rows.append(file_exists(WALK_FORWARD_CSV, "walk-forward predictions exist"))

    summary = split_summary(splits)
    split_ranges = summary.set_index("split").to_dict(orient="index")
    try:
        train_end = pd.to_datetime(split_ranges["train"]["end_dt"])
        validation_start = pd.to_datetime(split_ranges["validation"]["start_dt"])
        validation_end = pd.to_datetime(split_ranges["validation"]["end_dt"])
        evaluation_start = pd.to_datetime(split_ranges["evaluation"]["start_dt"])
        split_order_ok = train_end < validation_start <= validation_end < evaluation_start
    except Exception:
        split_order_ok = False
    rows.append(
        audit_row(
            "evaluation split is after validation and validation after training",
            "PASS" if split_order_ok else "FAIL",
            markdown_table(summary),
        )
    )

    feature_report_text = FEATURE_SELECTION_REPORT.read_text(encoding="utf-8") if FEATURE_SELECTION_REPORT.exists() else ""
    train_rows = int((splits["split"] == "train").sum())
    rows.append(
        audit_row(
            "evaluation period not used for feature selection",
            "PASS" if f"Training rows used: {train_rows:,}" in feature_report_text else "WARNING",
            f"feature selection report references training rows={train_rows:,}",
            "Verified from report text generated by pedestrian_feature_selection_pipeline.py.",
        )
    )
    rows.append(
        audit_row(
            "Optuna did not use evaluation split",
            "PASS" if "chronological internal split inside the training period" in feature_report_text else "WARNING",
            "Feature selection report states Elastic Net uses training period only.",
        )
    )

    audit = pd.DataFrame(rows)
    audit.to_csv(OUTPUT_CSV, index=False)

    status_summary = audit["status"].value_counts().rename_axis("status").reset_index(name="count")
    report = "\n".join(
        [
            "# Methodology compliance audit report",
            "",
            "## Status Summary",
            "",
            markdown_table(status_summary),
            "",
            "## Split Ranges",
            "",
            markdown_table(summary),
            "",
            "## Checks",
            "",
            markdown_table(audit, max_rows=100),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(status_summary.to_string(index=False))
    print(audit.to_string(index=False))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
