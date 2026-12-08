"""Create chronological event-group splits and five held-out attack splits.

Uses clean split_start_time/split_group_id bookkeeping from the attack table;
neither field is a model feature. Each source event group is assigned to one
split. Each secondary split holds out one attack type and assigns the complete
source-event group to its test partition to avoid template/event leakage.

Run after generate_synthetic_attacks.py and prepare_point_in_time_features.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MESSAGE_PATH = BASE_DIR / "data" / "wzdx_synthetic_attack_messages.csv"
FEATURE_PATH = BASE_DIR / "data" / "wzdx_point_in_time_features.csv"
OUTPUT_PATH = BASE_DIR / "data" / "wzdx_model_splits.csv"
SUMMARY_PATH = BASE_DIR / "data" / "wzdx_split_summary.json"
HOLDOUT_ATTACK_TYPES = ["location_spoofing", "false_lane_closure_proxy",
                        "incorrect_restriction_proxy", "timestamp_manipulation",
                        "false_work_zone"]


def group_split(groups: pd.DataFrame) -> dict[str, str]:
    groups = groups.sort_values(["split_start_time", "split_group_id"], kind="stable")
    n = len(groups)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)
    mapping = {}
    for pos, group_id in enumerate(groups["split_group_id"]):
        mapping[str(group_id)] = (
            "train" if pos < train_end else "validation" if pos < validation_end else "test"
        )
    return mapping


def count_table(frame: pd.DataFrame, column: str) -> dict:
    out = {}
    for split, part in frame.groupby(column, sort=False):
        out[str(split)] = {
            "rows": int(len(part)),
            "event_groups": int(part["split_group_id"].nunique()),
            "malicious_rows": int(part["is_malicious"].sum()),
            "malicious_fraction": float(part["is_malicious"].mean()),
            "attack_type_counts": {
                str(k): int(v) for k, v in part["attack_type"].value_counts().items()
            },
            "group_start_min": part["split_start_time"].min().isoformat(),
            "group_start_max": part["split_start_time"].max().isoformat(),
        }
    return out


def main() -> None:
    messages = pd.read_csv(MESSAGE_PATH, low_memory=False)
    features = pd.read_csv(FEATURE_PATH, low_memory=False)
    required_message = {"event_id", "split_group_id", "split_start_time", "is_malicious", "attack_type"}
    if missing := required_message - set(messages.columns):
        raise ValueError(f"Message table lacks split fields: {sorted(missing)}")
    if "event_id" not in features or features["event_id"].duplicated().any():
        raise ValueError("Feature table must have unique event_id values")
    if messages["event_id"].duplicated().any():
        raise ValueError("Message table must have unique event_id values")

    messages["event_id"] = messages["event_id"].astype(str)
    messages["split_group_id"] = messages["split_group_id"].astype(str)
    messages["split_start_time"] = pd.to_datetime(
        messages["split_start_time"], utc=True, errors="coerce", format="mixed"
    )
    if messages["split_start_time"].isna().any():
        raise ValueError("Every message must have a valid clean split start time")
    groups = messages[["split_group_id", "split_start_time"]].drop_duplicates()
    if groups["split_group_id"].duplicated().any():
        raise ValueError("A split group has inconsistent clean start times")

    primary_map = group_split(groups)
    messages["chronological_split"] = messages["split_group_id"].map(primary_map)
    if messages["chronological_split"].isna().any():
        raise AssertionError("Some rows were not assigned to chronological split")

    holdout_maps = {}
    for attack_type in HOLDOUT_ATTACK_TYPES:
        column = f"holdout_{attack_type}_split"
        heldout_groups = set(messages.loc[
            messages["attack_type"].eq(attack_type), "split_group_id"
        ])
        remaining_groups = groups[~groups["split_group_id"].isin(heldout_groups)]
        holdout_map = group_split(remaining_groups)
        holdout_map.update({group_id: "test" for group_id in heldout_groups})
        messages[column] = messages["split_group_id"].map(holdout_map)
        holdout_maps[attack_type] = column
    messages["attack_type_holdout_split"] = messages["holdout_false_work_zone_split"]

    # Attach only features and separate supervision fields. Do not merge the
    # message payload/truth columns into the model table.
    result = features.merge(
        messages[["event_id", "split_group_id", "split_start_time", "chronological_split",
                  "attack_type_holdout_split", *holdout_maps.values()]],
        on="event_id", how="left", validate="one_to_one",
    )
    if result["chronological_split"].isna().any():
        raise ValueError("Some feature rows have no matching split")
    if result.groupby("split_group_id")["chronological_split"].nunique().max() != 1:
        raise AssertionError("A source event group spans multiple chronological splits")
    for column in holdout_maps.values():
        if result.groupby("split_group_id")[column].nunique().max() != 1:
            raise AssertionError(f"A source event group spans multiple splits in {column}")

    result.to_csv(OUTPUT_PATH, index=False)
    summary = {
        "method": "chronological sort by clean split_start_time; group assignment; 70/15/15",
        "holdout_method": "leave-one-attack-type-out; all source-template groups containing the held-out type assigned to test",
        "total_event_groups": int(groups["split_group_id"].nunique()),
        "total_message_rows": int(len(result)),
        "chronological_splits": count_table(result, "chronological_split"),
        "attack_type_holdout_splits": {
            attack: count_table(result, column)
            for attack, column in holdout_maps.items()
        },
        "heldout_attack_types": HOLDOUT_ATTACK_TYPES,
        "split_columns_are_metadata_not_model_features": [
            "event_id", "split_group_id", "split_start_time", "chronological_split",
            "attack_type_holdout_split", *holdout_maps.values(),
        ],
        "model_input_columns": [
            c for c in features.columns if c not in
            {"event_id", "is_malicious", "attack_type", "attack_family"}
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote split feature table: {OUTPUT_PATH}")
    print(f"Wrote split report: {SUMMARY_PATH}")
    print("Chronological split rows:", {k: v["rows"] for k, v in summary["chronological_splits"].items()})
    print("Attack-holdout test rows:", {
        attack: values["test"]["rows"]
        for attack, values in summary["attack_type_holdout_splits"].items()
    })


if __name__ == "__main__":
    main()
