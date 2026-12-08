"""Audit event dates and create a clean, one-message-per-event baseline table.

Receive times are deterministic synthetic samples within event validity
intervals. They are not observed WZDx transmission times. Clean source values
are retained under truth_*; model-visible fields use reported_*.

Run: python3 prepare_message_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "data" / "wzdx_analysis.csv"
OUTPUT_PATH = BASE_DIR / "data" / "wzdx_message_baseline.csv"
AUDIT_PATH = BASE_DIR / "data" / "wzdx_temporal_audit.json"
AS_OF = pd.Timestamp("2026-12-03T00:00:00Z")
RANDOM_SEED = 20261203


def main() -> None:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing cleaned event data: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH, low_memory=False)
    required = {
        "event_id", "start_time", "end_time", "start_lon", "start_lat",
        "end_lon", "end_lat", "centroid_lon", "centroid_lat",
        "vehicle_impact", "work_zone_type", "workers_present",
        "data_source_id", "start_date_verified", "end_date_verified",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Input is missing required fields: {sorted(missing)}")
    if data.empty or data["event_id"].isna().any():
        raise ValueError("Input must have non-empty event IDs")
    data["event_id"] = data["event_id"].astype(str)
    if data["event_id"].duplicated().any():
        raise ValueError("Input contains duplicate event IDs")

    starts = pd.to_datetime(data["start_time"], errors="coerce", utc=True)
    ends = pd.to_datetime(data["end_time"], errors="coerce", utc=True)
    invalid = starts.isna() | ends.isna() | (ends <= starts)
    if invalid.any():
        raise ValueError(f"Found {int(invalid.sum())} rows with invalid event intervals")

    future_end = ends > AS_OF
    far_future_end = ends > AS_OF + pd.Timedelta(days=365)
    future_start = starts > AS_OF
    duration_days = (ends - starts).dt.total_seconds() / 86400.0

    # One reproducible synthetic receive time per event. Use nanoseconds and
    # stay strictly inside each half-open validity interval.
    rng = np.random.default_rng(RANDOM_SEED)
    start_ns = starts.astype("int64").to_numpy()
    interval_ns = (ends - starts).dt.total_seconds().to_numpy() * 1e9
    offsets = np.floor(rng.random(len(data)) * interval_ns).astype("int64")
    offsets = np.minimum(offsets, (ends.astype("int64").to_numpy() - start_ns) - 1)
    receive_times = pd.to_datetime(start_ns + offsets, utc=True)

    observed_fields = [
        "event_name", "event_type", "data_source_id", "road_names",
        "start_time", "end_time", "start_lon", "start_lat", "end_lon",
        "end_lat", "centroid_lon", "centroid_lat", "vehicle_impact",
        "work_zone_type", "workers_present", "start_date_verified",
        "end_date_verified", "start_position_verified", "end_position_verified",
        "location_method", "worker_presence_method", "worker_presence_confidence",
    ]
    observed_fields = [column for column in observed_fields if column in data.columns]

    messages = pd.DataFrame({"event_id": data["event_id"]})
    for column in observed_fields:
        messages[f"truth_{column}"] = data[column]
        messages[f"reported_{column}"] = data[column]
    messages["receive_time"] = receive_times
    messages["receive_time_is_synthetic"] = True
    messages["is_malicious"] = np.int8(0)
    messages["attack_type"] = "none"
    messages["attack_family"] = "none"

    if messages["event_id"].duplicated().any() or len(messages) != len(data):
        raise AssertionError("Message table must contain exactly one row per event")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    messages.to_csv(OUTPUT_PATH, index=False)

    # Fields requested by attack design but absent from source are explicitly
    # recorded, so later work does not mistake a synthetic value for observed data.
    unavailable = [
        field for field in ["update_time", "lane_count", "closed_lanes", "speed_limit"]
        if field not in data.columns
    ]
    audit = {
        "as_of_utc": AS_OF.isoformat(),
        "input_file": str(INPUT_PATH.relative_to(BASE_DIR)),
        "event_count": int(len(data)),
        "snapshot_count": 1128,
        "snapshot_first_date": "2024-11-19",
        "snapshot_last_date": "2027-12-21",
        "snapshot_end_date_is_future": True,
        "start_time_min_utc": starts.min().isoformat(),
        "start_time_max_utc": starts.max().isoformat(),
        "end_time_min_utc": ends.min().isoformat(),
        "end_time_max_utc": ends.max().isoformat(),
        "events_with_end_after_as_of": int(future_end.sum()),
        "events_with_end_over_365_days_after_as_of": int(far_future_end.sum()),
        "events_with_start_after_as_of": int(future_start.sum()),
        "event_duration_days_median": float(duration_days.median()),
        "event_duration_days_p95": float(duration_days.quantile(0.95)),
        "events_over_365_days_duration": int((duration_days > 365).sum()),
        "invalid_event_intervals": int(invalid.sum()),
        "receive_time_method": (
            f"Uniform deterministic sample within [start_time, end_time), "
            f"numpy default_rng seed {RANDOM_SEED}; synthetic, not observed"
        ),
        "unavailable_source_fields": unavailable,
        "message_output_file": str(OUTPUT_PATH.relative_to(BASE_DIR)),
        "message_rows": int(len(messages)),
        "message_columns": int(len(messages.columns)),
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Created {len(messages):,} baseline messages: {OUTPUT_PATH}")
    print(f"Wrote temporal audit: {AUDIT_PATH}")
    print(
        f"Events ending after {AS_OF.date()}: {int(future_end.sum()):,}; "
        f"more than one year beyond: {int(far_future_end.sum()):,}"
    )
    print(f"Unavailable source fields: {', '.join(unavailable)}")


if __name__ == "__main__":
    main()
