"""Create a reproducible first single-message synthetic attack benchmark.

Input is data/wzdx_message_baseline.csv. Output is
data/wzdx_synthetic_attack_messages.csv. Only reported_* values are attacked;
truth_* stays intact for real-event rows. False-work-zone rows are explicitly
synthetic and have no source ground-truth event. Labels/IDs must never be model
inputs. Run: python3 generate_synthetic_attacks.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "data" / "wzdx_message_baseline.csv"
OUTPUT = BASE_DIR / "data" / "wzdx_synthetic_attack_messages.csv"
SEED = 20261204
MALICIOUS_RATE = 0.12


def main() -> None:
    df = pd.read_csv(INPUT, low_memory=False)
    n = len(df)
    if n == 0 or df["event_id"].duplicated().any():
        raise ValueError("Expected a non-empty baseline with unique event IDs")
    needed = ["reported_start_lon", "reported_start_lat", "reported_end_lon",
              "reported_end_lat", "reported_centroid_lon", "reported_centroid_lat",
              "reported_vehicle_impact", "reported_work_zone_type", "receive_time"]
    missing = sorted(set(needed) - set(df.columns))
    if missing:
        raise ValueError(f"Baseline lacks attack fields: {missing}")

    rng = np.random.default_rng(SEED)
    attack_names = ["location_spoofing", "false_lane_closure_proxy",
                    "incorrect_restriction_proxy", "timestamp_manipulation",
                    "false_work_zone"]
    # Target approximately 12% malicious in the final table, including the
    # extra fabricated-event rows: m / (n + m) ~= rate.
    malicious_count = int(round(n * MALICIOUS_RATE / (1.0 - MALICIOUS_RATE)))
    altered = df.copy()
    # Split-only provenance fields: never use as model predictors. Keeping
    # synthetic false zones grouped with their source template prevents the
    # same underlying event from appearing in multiple data splits.
    altered["split_group_id"] = altered["event_id"].astype(str)
    altered["split_start_time"] = altered["truth_start_time"]
    altered["is_malicious"] = 0
    altered["attack_type"] = "none"
    altered["attack_family"] = "none"
    altered["attack_parameters"] = "{}"

    attack_counts = {}
    synthetic_rows = []
    impact_values = altered["reported_vehicle_impact"].dropna().astype(str).unique().tolist()
    work_types = altered["reported_work_zone_type"].dropna().astype(str).unique().tolist()
    if not impact_values or not work_types:
        raise ValueError("Need observed impact and work-zone categories for plausible mutations")

    # Allocate 114 cases per attack. For categorical proxy attacks, choose
    # attacked source rows so the *reported target-value marginal* matches the
    # clean empirical marginal. Every attacked value still changes, but the
    # model cannot solve the task from an overall category-frequency shift.
    impact_series = altered["reported_vehicle_impact"].fillna("unknown").astype(str).to_numpy()
    work_series = altered["reported_work_zone_type"].fillna("unknown").astype(str).to_numpy()
    work_type_counts = pd.Series(work_series).value_counts()
    impact_counts = pd.Series(impact_series).value_counts()
    attack_count = malicious_count // len(attack_names)
    work_attack_count = min(attack_count, int(work_type_counts.min()))
    impact_attack_count = min(attack_count, int(impact_counts.min() * 2))
    attack_count_by_type = {
        "incorrect_restriction_proxy": work_attack_count,
        "false_lane_closure_proxy": impact_attack_count,
        "false_work_zone": attack_count,
    }
    remaining_mutations = malicious_count - attack_count - work_attack_count - impact_attack_count
    attack_count_by_type["location_spoofing"] = remaining_mutations // 2
    attack_count_by_type["timestamp_manipulation"] = remaining_mutations - remaining_mutations // 2
    assignments = []
    used_indices: set[int] = set()

    def assign_categorical(attack_name: str, values: np.ndarray) -> None:
        n_attack = attack_count_by_type[attack_name]
        frequencies = pd.Series(values).value_counts(normalize=True)
        remaining = n_attack
        targets = list(frequencies.index)
        for target_pos, (target, frequency) in enumerate(frequencies.items()):
            needed = remaining if target_pos == len(targets) - 1 else int(round(n_attack * frequency))
            candidates = np.array([i for i, value in enumerate(values)
                                   if value != target and i not in used_indices], dtype=int)
            if needed > len(candidates):
                raise ValueError(f"Not enough source rows to balance {attack_name} values")
            chosen = rng.choice(candidates, size=needed, replace=False)
            for i in chosen:
                assignments.append((int(i), attack_name))
                used_indices.add(int(i))
            remaining -= needed

    assign_categorical("incorrect_restriction_proxy", work_series)
    assign_categorical("false_lane_closure_proxy", impact_series)
    for attack in ["location_spoofing", "timestamp_manipulation"]:
        candidates = np.array([i for i in range(n) if i not in used_indices], dtype=int)
        chosen = rng.choice(candidates, size=attack_count_by_type[attack], replace=False)
        for i in chosen:
            assignments.append((int(i), attack))
            used_indices.add(int(i))
    # False-work-zone rows are new fabricated messages; their donor is selected
    # separately and its clean event message remains unmodified.
    for _ in range(attack_count):
        assignments.append((int(rng.integers(0, n)), "false_work_zone"))
    rng.shuffle(assignments)

    for ix, attack in assignments:
        row = altered.loc[ix]
        if attack != "false_work_zone":
            altered.at[ix, "is_malicious"] = 1
            altered.at[ix, "attack_type"] = attack
            altered.at[ix, "attack_family"] = (
                "temporal" if attack == "timestamp_manipulation" else
                "content" if attack in {"false_lane_closure_proxy", "incorrect_restriction_proxy"}
                else "spatial"
            )
        params = {}

        if attack == "location_spoofing":
            # Log-uniform displacement spans subtle offsets and large moves.
            angle = float(rng.uniform(0, 2 * np.pi))
            distance_km = float(10 ** rng.uniform(np.log10(0.1), np.log10(8.0)))
            lat_delta = distance_km * np.sin(angle) / 111.0
            lon_scale = max(0.25, np.cos(np.radians(float(row["reported_centroid_lat"]))))
            lon_delta = distance_km * np.cos(angle) / (111.0 * lon_scale)
            for suffix in ("start", "end", "centroid"):
                altered.at[ix, f"reported_{suffix}_lat"] = float(row[f"reported_{suffix}_lat"]) + lat_delta
                altered.at[ix, f"reported_{suffix}_lon"] = float(row[f"reported_{suffix}_lon"]) + lon_delta
            params = {"offset_km": round(distance_km, 3), "bearing_degrees": round(float(np.degrees(angle)), 2)}

        elif attack == "false_lane_closure_proxy":
            # No lane-count/closed-lane fields exist in source. Use the
            # observed vehicle-impact category as an explicitly named proxy.
            alternatives = [x for x in impact_values if x != str(row["reported_vehicle_impact"])]
            if not alternatives:
                altered.at[ix, "attack_type"] = "none"
                altered.at[ix, "attack_family"] = "none"
                altered.at[ix, "is_malicious"] = 0
                continue
            new_value = str(rng.choice(alternatives))
            altered.at[ix, "reported_vehicle_impact"] = new_value
            params = {"field": "vehicle_impact (lane-closure proxy)", "new_value": new_value}

        elif attack == "incorrect_restriction_proxy":
            alternatives = [x for x in work_types if x != str(row["reported_work_zone_type"])]
            if not alternatives:
                altered.at[ix, "attack_type"] = "none"
                altered.at[ix, "attack_family"] = "none"
                altered.at[ix, "is_malicious"] = 0
                continue
            new_value = str(rng.choice(alternatives))
            altered.at[ix, "reported_work_zone_type"] = new_value
            params = {"field": "work_zone_type (restriction proxy)", "new_value": new_value}

        elif attack == "timestamp_manipulation":
            receive = pd.to_datetime(row["receive_time"], utc=True)
            offset_minutes = int(rng.integers(5, 72 * 60 + 1))
            if rng.random() < 0.5:
                field = "reported_start_time"
                manipulated = receive + pd.Timedelta(minutes=offset_minutes)
                reason = "reported start is after synthetic receive time"
            else:
                field = "reported_end_time"
                manipulated = receive - pd.Timedelta(minutes=offset_minutes)
                reason = "reported end is before synthetic receive time"
            altered.at[ix, field] = manipulated.isoformat()
            params = {"field": field.removeprefix("reported_"),
                      "offset_minutes": offset_minutes,
                      "direction": "after" if field == "reported_start_time" else "before",
                      "reason": reason}

        elif attack == "false_work_zone":
            # Append a fabricated event using an empirical template. Give it
            # a unique ID and a plausible nearby location; as a new event it
            # has no clean graph node/edges. Truth fields are intentionally NA.
            donor_ix = int(rng.integers(0, n))
            fabricated = df.iloc[donor_ix].copy()
            fake_id = f"synthetic-false-zone-{SEED}-{len(synthetic_rows):05d}"
            fabricated["event_id"] = fake_id
            fabricated["split_group_id"] = str(df.iloc[donor_ix]["event_id"])
            fabricated["split_start_time"] = df.iloc[donor_ix]["truth_start_time"]
            fabricated["is_malicious"] = 1
            fabricated["attack_type"] = attack
            fabricated["attack_family"] = "spatial"
            lat = float(fabricated["reported_centroid_lat"]) + float(rng.normal(0, 0.01))
            lon = float(fabricated["reported_centroid_lon"]) + float(rng.normal(0, 0.01))
            for suffix in ("start", "end", "centroid"):
                fabricated[f"reported_{suffix}_lat"] = lat
                fabricated[f"reported_{suffix}_lon"] = lon
            fabricated["reported_event_name"] = "Utility work zone"
            fabricated["attack_parameters"] = '{"generation":"empirical template; displaced location; no graph node"}'
            for column in fabricated.index:
                if column.startswith("truth_"):
                    fabricated[column] = pd.NA
            fabricated["receive_time_is_synthetic"] = True
            fabricated["receive_time"] = pd.to_datetime(fabricated["receive_time"], utc=True).isoformat()
            receive = pd.to_datetime(fabricated["receive_time"], utc=True)
            age_hours = float(10 ** rng.uniform(np.log10(6.0), np.log10(24.0 * 90.0)))
            fabricated["reported_start_time"] = (receive - pd.Timedelta(hours=age_hours)).isoformat()
            synthetic_rows.append(fabricated)
            params = {"template_event_id": str(altered.iloc[donor_ix]["event_id"]),
                      "graph_node_present": False,
                      "sampled_elapsed_hours": round(age_hours, 2)}
            attack_counts[attack] = attack_counts.get(attack, 0) + 1
            continue

        altered.at[ix, "attack_parameters"] = __import__("json").dumps(params, sort_keys=True)
        attack_counts[attack] = attack_counts.get(attack, 0) + 1

    if synthetic_rows:
        altered = pd.concat([altered, pd.DataFrame(synthetic_rows)], ignore_index=True)
    # Prevent file row position from exposing appended fabricated events.
    altered = altered.iloc[rng.permutation(len(altered))].reset_index(drop=True)
    if altered["event_id"].duplicated().any():
        raise AssertionError("Generated message IDs are not unique")
    altered["is_malicious"] = altered["is_malicious"].astype("int8")
    actual_rate = float(altered["is_malicious"].mean())
    if not 0.10 <= actual_rate <= 0.15:
        raise AssertionError(f"Malicious fraction {actual_rate:.3f} is outside 10-15%")

    altered.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(altered):,} messages to {OUTPUT}")
    print(f"Malicious: {int(altered['is_malicious'].sum()):,} ({actual_rate:.1%})")
    print("Attack counts (including false-zone synthetic rows):")
    print(altered.loc[altered.is_malicious.eq(1), "attack_type"].value_counts().to_string())
    print("\nNote: lane closure and restriction attacks use labeled source-field proxies;")
    print("no lane counts, closed-lane values, or speed limits are present in the source.")


if __name__ == "__main__":
    main()
