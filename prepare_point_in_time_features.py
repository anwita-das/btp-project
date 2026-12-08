"""Build leakage-aware features from attacked reported messages.

All predictors are recomputed from reported_* fields and receive_time. Spatial
neighbors are re-derived at each receive time from other messages received by
then, active at that time, and within the original 500 m graph radius. No
truth_*, label, ID, or all-lifetime summary is included in the model table.

Run after generate_synthetic_attacks.py:
    python3 prepare_point_in_time_features.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "data" / "wzdx_synthetic_attack_messages.csv"
OUTPUT = BASE_DIR / "data" / "wzdx_point_in_time_features.csv"
RADIUS_M = 500.0
EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat1, lat2 = np.radians(lat), np.radians(lats)
    dlat = lat2 - lat1
    dlon = np.radians(lons - lon)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bool_feature(series: pd.Series) -> pd.Series:
    return series.astype("string").str.lower().map({"true": 1.0, "false": 0.0})


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing attack messages: {INPUT}; run generate_synthetic_attacks.py first")
    messages = pd.read_csv(INPUT, low_memory=False)
    required = ["event_id", "receive_time", "is_malicious", "attack_type", "attack_family",
                "reported_start_time", "reported_end_time", "reported_centroid_lat",
                "reported_centroid_lon", "reported_start_lat", "reported_start_lon",
                "reported_end_lat", "reported_end_lon", "reported_vehicle_impact",
                "reported_work_zone_type"]
    missing = sorted(set(required) - set(messages.columns))
    if missing:
        raise ValueError(f"Attack-message table lacks required columns: {missing}")
    if messages["event_id"].duplicated().any():
        raise ValueError("Message IDs must be unique")

    # Baseline and appended synthetic rows serialize equivalent timestamps
    # with different separators/timezone spellings, so parse mixed formats.
    receive = pd.to_datetime(messages["receive_time"], utc=True, errors="coerce", format="mixed")
    start = pd.to_datetime(messages["reported_start_time"], utc=True, errors="coerce", format="mixed")
    end = pd.to_datetime(messages["reported_end_time"], utc=True, errors="coerce", format="mixed")
    coords = messages[["reported_centroid_lat", "reported_centroid_lon"]].apply(pd.to_numeric, errors="coerce")
    lat = coords.iloc[:, 0].to_numpy(dtype=float)
    lon = coords.iloc[:, 1].to_numpy(dtype=float)
    valid_coords = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    if receive.isna().any():
        raise ValueError("Missing or invalid receive_time values")

    # Build numeric predictors solely from reported payload and receive time.
    feats = pd.DataFrame(index=messages.index)
    feats["receive_hour_sin"] = np.sin(2 * np.pi * receive.dt.hour / 24)
    feats["receive_hour_cos"] = np.cos(2 * np.pi * receive.dt.hour / 24)
    feats["receive_weekday_sin"] = np.sin(2 * np.pi * receive.dt.dayofweek / 7)
    feats["receive_weekday_cos"] = np.cos(2 * np.pi * receive.dt.dayofweek / 7)
    feats["reported_start_before_receive"] = (start.notna() & (start <= receive)).astype("int8")
    feats["reported_end_after_receive"] = (end.notna() & (end > receive)).astype("int8")
    feats["reported_interval_valid"] = (start.notna() & end.notna() & (end > start)).astype("int8")
    feats["reported_active_at_receive"] = (
        start.notna() & end.notna() & (start <= receive) & (receive < end)
    ).astype("int8")
    age_days = (receive - start).dt.total_seconds() / 86400.0
    feats["reported_elapsed_since_start_days"] = age_days.where(
        feats["reported_start_before_receive"].eq(1), np.nan
    ).clip(lower=0).fillna(0)
    feats["reported_coordinate_valid"] = valid_coords.astype("int8")

    # Recompute endpoint geometry from the attacked coordinates.
    slat = pd.to_numeric(messages["reported_start_lat"], errors="coerce").to_numpy(float)
    slon = pd.to_numeric(messages["reported_start_lon"], errors="coerce").to_numpy(float)
    elat = pd.to_numeric(messages["reported_end_lat"], errors="coerce").to_numpy(float)
    elon = pd.to_numeric(messages["reported_end_lon"], errors="coerce").to_numpy(float)
    endpoint_valid = np.isfinite(slat) & np.isfinite(slon) & np.isfinite(elat) & np.isfinite(elon)
    endpoint_distance = np.full(len(messages), np.nan)
    endpoint_distance[endpoint_valid] = haversine_m(
        slat[endpoint_valid], slon[endpoint_valid], elat[endpoint_valid], elon[endpoint_valid]
    ) / 1000.0
    feats["reported_endpoint_distance_km"] = endpoint_distance

    for col in ["reported_workers_present", "reported_start_date_verified",
                "reported_end_date_verified", "reported_start_position_verified",
                "reported_end_position_verified"]:
        if col in messages:
            feats[col.replace("reported_", "") + "_feature"] = bool_feature(messages[col])

    # Keep observed categoricals as categorical inputs; no source identifiers,
    # labels, truth fields, attack parameters, or attack-family columns included.
    categoricals = [col for col in ["reported_vehicle_impact", "reported_work_zone_type",
                                    "reported_event_type", "reported_location_method",
                                    "reported_worker_presence_confidence"] if col in messages]
    for col in categoricals:
        feats[col.replace("reported_", "") + "_category"] = messages[col].fillna("unknown").astype(str)

    # Point-in-time graph: other events must have been received already, be
    # active according to their reported interval, and lie within 500 m of the
    # focal message's reported location. This recomputes relationships after
    # location/timestamp attacks instead of copying clean graph degree.
    order = np.argsort(receive.astype("int64").to_numpy(), kind="stable")
    receive_ns = receive.astype("int64").to_numpy()
    start_ns = start.astype("int64").to_numpy()
    end_ns = end.astype("int64").to_numpy()
    active_time_valid = start.notna().to_numpy() & end.notna().to_numpy()
    neighbor_count = np.zeros(len(messages), dtype=np.int32)
    neighbor_mean_distance = np.full(len(messages), np.nan)
    neighbor_weighted_degree = np.zeros(len(messages), dtype=float)
    impact_disagreement = np.zeros(len(messages), dtype=float)
    type_disagreement = np.zeros(len(messages), dtype=float)
    neighbor_worker_fraction = np.zeros(len(messages), dtype=float)
    impact_values = messages["reported_vehicle_impact"].fillna("unknown").astype(str).to_numpy()
    type_values = messages["reported_work_zone_type"].fillna("unknown").astype(str).to_numpy()
    workers = bool_feature(messages.get("reported_workers_present", pd.Series("unknown", index=messages.index))).fillna(0).to_numpy(float)
    candidates_seen: list[int] = []

    for pos in order:
        now = receive_ns[pos]
        if valid_coords[pos]:
            if candidates_seen:
                cand = np.asarray(candidates_seen, dtype=int)
                active = active_time_valid[cand] & (start_ns[cand] <= now) & (now < end_ns[cand])
                cand = cand[active & valid_coords[cand]]
                cand = cand[cand != pos]
                if len(cand):
                    distances = haversine_m(lat[pos], lon[pos], lat[cand], lon[cand])
                    close = distances <= RADIUS_M
                    close_candidates = cand[close]
                    distances = distances[close]
                    if len(distances):
                        neighbor_count[pos] = len(distances)
                        neighbor_mean_distance[pos] = float(distances.mean())
                        neighbor_weighted_degree[pos] = float(np.sum(1.0 / (1.0 + distances / 1000.0)))
                        impact_disagreement[pos] = float(np.mean(impact_values[close_candidates] != impact_values[pos]))
                        type_disagreement[pos] = float(np.mean(type_values[close_candidates] != type_values[pos]))
                        neighbor_worker_fraction[pos] = float(np.mean(workers[close_candidates]))
        candidates_seen.append(int(pos))

    feats["reported_active_neighbor_count_500m"] = neighbor_count
    # Encode isolation explicitly through count=0 and a fixed boundary value;
    # don't let an NA/missingness marker become an attack-label shortcut.
    feats["reported_neighbor_mean_distance_m"] = np.where(
        neighbor_count > 0, neighbor_mean_distance, RADIUS_M
    )
    feats["reported_neighbor_weighted_degree_500m"] = neighbor_weighted_degree
    feats["reported_neighbor_impact_disagreement_fraction"] = impact_disagreement
    feats["reported_neighbor_work_zone_type_disagreement_fraction"] = type_disagreement
    feats["reported_neighbor_workers_present_fraction"] = neighbor_worker_fraction

    # Supervision columns are appended only after feature derivation. IDs and
    # labels must be excluded from X by downstream model code.
    output = feats.copy()
    output.insert(0, "event_id", messages["event_id"].astype(str))
    output["is_malicious"] = messages["is_malicious"].astype("int8")
    output["attack_type"] = messages["attack_type"].fillna("none").astype(str)
    output["attack_family"] = messages["attack_family"].fillna("none").astype(str)

    feature_cols = [c for c in feats.columns]
    if set(feature_cols) & {"is_malicious", "attack_type", "attack_family", "event_id"}:
        raise AssertionError("Labels or identifiers accidentally entered the feature columns")
    if len(output) != len(messages) or output["event_id"].duplicated().any():
        raise AssertionError("Output must have one row per input message")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(output):,} feature rows and {len(feature_cols)} predictors to {OUTPUT}")
    print(f"Categorical predictors: {', '.join(categoricals)}")
    print("Features use reported fields and point-in-time 500 m neighbors; no truth fields are included.")


if __name__ == "__main__":
    main()
