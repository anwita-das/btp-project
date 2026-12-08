"""Audit obvious label shortcuts in the synthetic benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MESSAGES = ROOT / "data" / "wzdx_synthetic_attack_messages.csv"
FEATURES = ROOT / "data" / "wzdx_point_in_time_features.csv"
SPLITS = ROOT / "data" / "wzdx_model_splits.csv"
OUT = ROOT / "data" / "trust_shortcut_audit.json"
FORBIDDEN = {"event_id", "split_group_id", "split_start_time", "chronological_split",
             "attack_type_holdout_split", "is_malicious", "attack_type", "attack_family"}


def main() -> None:
    messages = pd.read_csv(MESSAGES, low_memory=False)
    features = pd.read_csv(FEATURES, low_memory=False)
    split = pd.read_csv(SPLITS, low_memory=False)
    with open(ROOT / "data" / "wzdx_split_summary.json", encoding="utf-8") as handle:
        model_columns = json.load(handle)["model_input_columns"]
    y = features["is_malicious"].astype(int)
    prevalence = float(y.mean())

    leakage_columns = sorted(
        c for c in model_columns
        if c in FORBIDDEN or c.endswith("_split") or c.startswith("truth_")
    )
    truth_columns = [c for c in model_columns if c.startswith("truth_")]
    attack_meta_in_features = [c for c in model_columns if c in {"attack_parameters", "attack_type", "attack_family"}]
    predictors = features[model_columns]

    missingness = {}
    for col in model_columns:
        miss = predictors[col].isna()
        if miss.any():
            missingness[col] = {
                "missing_fraction": float(miss.mean()),
                "malicious_rate_when_missing": float(y[miss].mean()) if miss.any() else None,
                "malicious_rate_when_present": float(y[~miss].mean()) if (~miss).any() else None,
            }

    categorical = {}
    for col in predictors.select_dtypes(include=["object", "string"]).columns:
        rates = predictors.assign(_y=y).groupby(col, dropna=False)["_y"].agg(["mean", "count"])
        categorical[col] = {
            str(value): {"malicious_rate": float(row["mean"]), "count": int(row["count"])}
            for value, row in rates.iterrows()
        }

    row_order_rate = float(messages["is_malicious"].mean())
    first_half = float(messages.iloc[:len(messages)//2]["is_malicious"].mean())
    second_half = float(messages.iloc[len(messages)//2:]["is_malicious"].mean())

    group_overlap = {}
    split_columns = [c for c in split.columns if c.endswith("_split")]
    for col in split_columns:
        group_overlap[col] = int(split.groupby("split_group_id")[col].nunique().max())

    report = {
        "rows": int(len(features)),
        "malicious_prevalence": prevalence,
        "truth_fields_in_model_feature_table": truth_columns,
        "forbidden_ids_or_split_metadata_in_feature_table": leakage_columns,
        "attack_labels_or_parameters_in_model_feature_table": attack_meta_in_features,
        "feature_missingness_by_class": missingness,
        "categorical_class_rates": categorical,
        "message_order": {
            "overall_malicious_fraction": row_order_rate,
            "first_half_malicious_fraction": first_half,
            "second_half_malicious_fraction": second_half,
            "absolute_half_difference": abs(first_half - second_half),
        },
        "maximum_splits_per_source_group": group_overlap,
        "heldout_false_work_zone_in_train": int(
            ((split.attack_type == "false_work_zone")
             & (split.attack_type_holdout_split == "train")).sum()
        ),
        "interpretation": (
            "Descriptive checks for direct shortcuts only. Categorical attack-field shifts and the "
            "synthetic attack mechanism can still make this benchmark easier than real trust detection."
        ),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"Forbidden metadata in model features: {len(leakage_columns)}")
    print(f"Truth columns in model features: {len(truth_columns)}")
    print(f"Feature columns with missing values: {len(missingness)}")
    print(f"Row-order malicious fraction halves: {first_half:.3f}, {second_half:.3f}")


if __name__ == "__main__":
    main()
