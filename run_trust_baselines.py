"""Run rule, message-only XGBoost, and graph-augmented XGBoost baselines.

Requires xgboost (CPU build). NumPy/pandas suffice for feature handling and
metrics. Thresholds are selected on validation only. The chronological split
is the primary result; the second experiment holds out false_work_zone.

Run: python3 run_trust_baselines.py
"""

from __future__ import annotations

import json
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "data" / "wzdx_model_splits.csv"
OUT_METRICS = BASE_DIR / "data" / "trust_baseline_metrics.csv"
OUT_CALIBRATION = BASE_DIR / "data" / "trust_baseline_calibration.csv"
OUT_JSON = BASE_DIR / "data" / "trust_baseline_summary.json"
SEEDS = [11, 23, 37]
GRAPH_FEATURES = ["reported_active_neighbor_count_500m",
                  "reported_neighbor_mean_distance_m",
                  "reported_neighbor_weighted_degree_500m",
                  "reported_neighbor_impact_disagreement_fraction",
                  "reported_neighbor_work_zone_type_disagreement_fraction",
                  "reported_neighbor_workers_present_fraction"]
TEMPORAL_FEATURES = ["receive_hour_sin", "receive_hour_cos", "receive_weekday_sin",
                     "receive_weekday_cos", "reported_start_before_receive",
                     "reported_end_after_receive", "reported_interval_valid",
                     "reported_active_at_receive", "reported_elapsed_since_start_days"]
META_LABELS = {"event_id", "split_group_id", "split_start_time", "chronological_split",
               "attack_type_holdout_split", "is_malicious", "attack_type", "attack_family"}


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    y = y[order]
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    precision = np.cumsum(y) / (np.arange(len(y)) + 1)
    return float((precision * y).sum() / positives)


def f1_score(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.r_[0.0, score, 1.0])
    values = [(f1_score(y, (score >= t).astype(int)), float(t)) for t in candidates]
    return max(values, key=lambda item: (item[0], -item[1]))[1]


def ece_brier(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    for low in np.linspace(0, 0.9, 10):
        high = low + 0.1
        mask = (p >= low) & ((p < high) if high < 1 else (p <= high))
        if mask.any():
            ece += float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
    return ece, brier


def metrics_for(y: np.ndarray, p: np.ndarray, threshold: float,
                types: pd.Series, model: str, split_name: str, seed: int) -> tuple[dict, list[dict]]:
    pred = (p >= threshold).astype(int)
    ece, brier = ece_brier(y, p)
    row = {"experiment": split_name, "model": model, "seed": seed,
           "rows": len(y), "positives": int(y.sum()), "positive_rate": float(y.mean()),
           "threshold_from_validation": threshold, "pr_auc": average_precision(y, p),
           "f1": f1_score(y, pred), "precision": float(((pred == 1) & (y == 1)).sum() / max(1, (pred == 1).sum())),
           "recall": float(((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum())),
           "ece_10_bins": ece, "brier_score": brier}
    recalls = []
    for attack in sorted(set(types) - {"none"}):
        mask = types.to_numpy() == attack
        recalls.append({"experiment": split_name, "model": model, "seed": seed,
                        "attack_type": attack, "count": int(mask.sum()),
                        "recall": float(pred[mask].mean()) if mask.any() else float("nan")})
    return row, recalls


def rule_score(frame: pd.DataFrame) -> np.ndarray:
    # Transparent anomaly rules based only on reported-payload consistency
    # and recomputed point-in-time context. Validation chooses the threshold.
    score = np.zeros(len(frame), dtype=float)
    score += 0.30 * (frame["reported_interval_valid"].to_numpy() == 0)
    score += 0.25 * (frame["reported_coordinate_valid"].to_numpy() == 0)
    score += 0.25 * (frame["reported_active_at_receive"].to_numpy() == 0)
    score += 0.20 * (frame["reported_active_neighbor_count_500m"].to_numpy() == 0)
    return score / score.max() if score.max() else score


def prepare_matrices(train: pd.DataFrame, others: list[pd.DataFrame], columns: list[str]):
    cats = [c for c in columns if train[c].dtype == object]
    nums = [c for c in columns if c not in cats]
    medians = train[nums].apply(pd.to_numeric, errors="coerce").median().fillna(0)
    train_num = train[nums].apply(pd.to_numeric, errors="coerce").fillna(medians)
    levels = {c: sorted(train[c].fillna("unknown").astype(str).unique()) for c in cats}

    def convert(frame):
        numeric = frame[nums].apply(pd.to_numeric, errors="coerce").fillna(medians)
        pieces = [numeric.to_numpy(dtype=float)]
        for col in cats:
            cats_values = pd.Categorical(frame[col].fillna("unknown").astype(str), categories=levels[col])
            encoded = pd.get_dummies(cats_values).reindex(columns=levels[col], fill_value=0)
            pieces.append(encoded.to_numpy(dtype=float))
        return np.concatenate(pieces, axis=1).astype(np.float32)

    return convert(train), [convert(frame) for frame in others]


def run_experiment(frame: pd.DataFrame, split_col: str, experiment_name: str,
                   feature_columns: list[str], xgb_module,
                   heldout_attack_type: str | None = None):
    train = frame[frame[split_col] == "train"].copy()
    valid = frame[frame[split_col] == "validation"].copy()
    test = frame[frame[split_col] == "test"].copy()
    if heldout_attack_type is not None:
        # Isolate unseen-attack generalization: held-out attack vs benign only.
        test = test[test["attack_type"].isin(["none", heldout_attack_type])].copy()
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError(f"Empty split in {experiment_name}")
    y_train = train["is_malicious"].to_numpy(dtype=np.int32)
    y_valid = valid["is_malicious"].to_numpy(dtype=np.int32)
    y_test = test["is_malicious"].to_numpy(dtype=np.int32)
    results, recall_rows, calibration_rows, prediction_rows = [], [], [], []

    for seed in SEEDS:
        # Rule baseline
        rule_valid = rule_score(valid)
        threshold = best_threshold(y_valid, rule_valid)
        row, recalls = metrics_for(y_test, rule_score(test), threshold,
                                   test["attack_type"].astype(str), "rule", experiment_name, seed)
        results.append(row); recall_rows.extend(recalls)
        for i, (_, record) in enumerate(test.iterrows()):
            prediction_rows.append({"experiment": experiment_name, "model": "rule", "seed": seed,
                                    "event_id": record["event_id"], "split_group_id": record["split_group_id"],
                                    "is_malicious": int(y_test[i]), "attack_type": record["attack_type"],
                                    "probability": float(rule_score(test)[i]),
                                    "threshold": threshold})
        for i in range(10):
            lo, hi = i / 10, (i + 1) / 10
            p = rule_score(test); mask = (p >= lo) & ((p < hi) if i < 9 else (p <= hi))
            if mask.any():
                calibration_rows.append({"experiment": experiment_name, "model": "rule", "seed": seed,
                                         "bin": i, "count": int(mask.sum()),
                                         "mean_score": float(p[mask].mean()),
                                         "observed_rate": float(y_test[mask].mean())})

        payload_cols = [c for c in feature_columns if c not in GRAPH_FEATURES + TEMPORAL_FEATURES]
        message_cols = [c for c in feature_columns if c not in GRAPH_FEATURES]
        model_sets = [
            ("xgboost_payload_only", payload_cols),
            ("xgboost_temporal_only", [c for c in TEMPORAL_FEATURES if c in feature_columns]),
            ("xgboost_message", message_cols),  # payload + temporal
            ("xgboost_graph_only", [c for c in GRAPH_FEATURES if c in feature_columns]),
            ("xgboost_graph", feature_columns),  # payload + temporal + graph
        ]
        for model_name, cols in model_sets:
            x_train, [x_valid, x_test] = prepare_matrices(train, [valid, test], cols)
            dtrain = xgb_module.DMatrix(x_train, label=y_train)
            dvalid = xgb_module.DMatrix(x_valid)
            dtest = xgb_module.DMatrix(x_test)
            model = xgb_module.train(
                {"max_depth": 3, "eta": 0.05, "subsample": 0.85,
                 "colsample_bytree": 0.85, "min_child_weight": 3,
                 "lambda": 2.0, "objective": "binary:logistic",
                 "eval_metric": "logloss", "tree_method": "hist",
                 "nthread": 2, "seed": seed},
                dtrain, num_boost_round=180, verbose_eval=False,
            )
            p_valid = model.predict(dvalid)
            p_test = model.predict(dtest)
            threshold = best_threshold(y_valid, p_valid)
            row, recalls = metrics_for(y_test, p_test, threshold,
                                       test["attack_type"].astype(str), model_name,
                                       experiment_name, seed)
            results.append(row); recall_rows.extend(recalls)
            for i, (_, record) in enumerate(test.iterrows()):
                prediction_rows.append({"experiment": experiment_name, "model": model_name, "seed": seed,
                                        "event_id": record["event_id"], "split_group_id": record["split_group_id"],
                                        "is_malicious": int(y_test[i]), "attack_type": record["attack_type"],
                                        "probability": float(p_test[i]), "threshold": threshold})
            for i in range(10):
                lo, hi = i / 10, (i + 1) / 10
                mask = (p_test >= lo) & ((p_test < hi) if i < 9 else (p_test <= hi))
                if mask.any():
                    calibration_rows.append({"experiment": experiment_name, "model": model_name,
                                             "seed": seed, "bin": i, "count": int(mask.sum()),
                                             "mean_score": float(p_test[mask].mean()),
                                             "observed_rate": float(y_test[mask].mean())})
            print(f"{experiment_name} {model_name} seed={seed}: PR-AUC={row['pr_auc']:.3f}, F1={row['f1']:.3f}")
    return results, recall_rows, calibration_rows, prediction_rows


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing {INPUT}")
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise SystemExit(
            "XGBoost is not installed. Install it in this Python environment with "
            "`python3 -m pip install xgboost`, then rerun."
        ) from exc

    frame = pd.read_csv(INPUT, low_memory=False)
    with open(BASE_DIR / "data" / "wzdx_split_summary.json", encoding="utf-8") as handle:
        columns = json.load(handle)["model_input_columns"]
    # Defensively ensure split bookkeeping and all labels never enter X.
    if set(columns) & META_LABELS or any(c.endswith("_split") for c in columns):
        raise AssertionError("Label/split metadata leakage in model feature list")
    primary = run_experiment(frame, "chronological_split", "chronological", columns, xgb)
    holdout_experiments = []
    for attack_type in ["location_spoofing", "false_lane_closure_proxy",
                        "incorrect_restriction_proxy", "timestamp_manipulation",
                        "false_work_zone"]:
        column = f"holdout_{attack_type}_split"
        holdout_experiments.append(run_experiment(
            frame, column, f"holdout_{attack_type}", columns, xgb,
            heldout_attack_type=attack_type,
        ))
    all_experiments = [primary, *holdout_experiments]
    all_metrics = sum((experiment[0] for experiment in all_experiments), [])
    all_recalls = sum((experiment[1] for experiment in all_experiments), [])
    all_calibration = sum((experiment[2] for experiment in all_experiments), [])
    all_predictions = sum((experiment[3] for experiment in all_experiments), [])
    variation = pd.DataFrame(all_metrics).groupby(["experiment", "model"])[
        ["pr_auc", "f1", "recall"]
    ].agg(["min", "max", "std"]).round(5)
    variation.columns = ["_".join(str(part) for part in column) for column in variation.columns]
    variation = variation.reset_index()
    pd.DataFrame(all_metrics).to_csv(OUT_METRICS, index=False)
    pd.DataFrame(all_recalls).to_csv(OUT_METRICS.with_name("trust_baseline_attack_recall.csv"), index=False)
    pd.DataFrame(all_calibration).to_csv(OUT_CALIBRATION, index=False)
    pd.DataFrame(all_predictions).to_csv(BASE_DIR / "data" / "trust_baseline_predictions.csv", index=False)
    # Dependency-free calibration diagram (mean reliability by bin, averaged
    # across seeds) for both experiments and all model variants.
    calibration = pd.DataFrame(all_calibration)
    svg_parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="760" viewBox="0 0 1000 760">',
                 '<rect width="100%" height="100%" fill="white"/>',
                 '<text x="500" y="24" text-anchor="middle" font-size="18">Trust score reliability (mean 10-bin calibration)</text>']
    panels = [("chronological", 35, 55), ("holdout_false_work_zone", 520, 55)]
    colors = {"rule": "#666666", "xgboost_payload_only": "#e41a1c", "xgboost_temporal_only": "#984ea3",
              "xgboost_message": "#377eb8", "xgboost_graph_only": "#4daf4a", "xgboost_graph": "#ff7f00"}
    for experiment, ox, oy in panels:
        w, h = 420, 300
        svg_parts.append(f'<text x="{ox+w/2}" y="{oy}" text-anchor="middle" font-size="15">{experiment}</text>')
        svg_parts.append(f'<path d="M {ox+40} {oy+h} V {oy+25} H {ox+w}" fill="none" stroke="#222"/>')
        svg_parts.append(f'<path d="M {ox+40} {oy+h-25} L {ox+w-20} {oy+45}" stroke="#aaa" stroke-dasharray="5,4"/>')
        svg_parts.append(f'<text x="{ox+w/2}" y="{oy+h+20}" text-anchor="middle" font-size="11">Mean predicted malicious probability</text>')
        subset = calibration[calibration.experiment == experiment]
        for model_name, part in subset.groupby("model"):
            mean_bins = part.groupby("bin").apply(lambda g: pd.Series({
                "x": np.average(g.mean_score, weights=g["count"]),
                "y": np.average(g.observed_rate, weights=g["count"]),
            }), include_groups=False).dropna()
            points = []
            for _, b in mean_bins.iterrows():
                px = ox + 40 + float(b.x) * (w - 60)
                py = oy + h - 25 - float(b.y) * (h - 55)
                points.append(f"{px:.1f},{py:.1f}")
                svg_parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{colors.get(model_name, "#000")}"/>')
            if points:
                svg_parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors.get(model_name, "#000")}" stroke-width="2"/>')
    legend_y = 730
    for i, (name, color) in enumerate(colors.items()):
        x = 25 + (i % 3) * 320
        y = legend_y + (i // 3) * 16
        svg_parts.append(f'<circle cx="{x}" cy="{y-4}" r="4" fill="{color}"/><text x="{x+10}" y="{y}" font-size="11">{name}</text>')
    svg_parts.append('</svg>')
    (BASE_DIR / "data" / "trust_baseline_calibration.svg").write_text("\n".join(svg_parts), encoding="utf-8")
    summary = {
        "input": str(INPUT.relative_to(BASE_DIR)),
        "seeds": SEEDS,
        "primary_experiment": "chronological_split",
        "generalization_experiments": [f"holdout_{attack}" for attack in [
            "location_spoofing", "false_lane_closure_proxy", "incorrect_restriction_proxy",
            "timestamp_manipulation", "false_work_zone"]],
        "threshold_policy": "maximize validation F1 for each seed/model; apply once to test",
        "metrics": ["PR-AUC", "F1", "precision", "recall", "per-attack recall", "10-bin ECE", "Brier score"],
        "feature_policy": "no IDs, truth fields, labels, attack parameters, or split metadata in X",
        "xgboost_version": xgb.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "model_parameters": {"max_depth": 3, "eta": 0.05, "subsample": 0.85,
                             "colsample_bytree": 0.85, "min_child_weight": 3,
                             "lambda": 2.0, "num_boost_round": 180,
                             "tree_method": "hist", "nthread": 2},
        "outputs": [str(p.relative_to(BASE_DIR)) for p in [OUT_METRICS,
            OUT_METRICS.with_name("trust_baseline_attack_recall.csv"), OUT_CALIBRATION,
            BASE_DIR / "data" / "trust_baseline_calibration.svg",
            BASE_DIR / "data" / "trust_baseline_predictions.csv"]],
        "mean_test_metrics": {
            f"{experiment}/{model}": values
            for (experiment, model), values in pd.DataFrame(all_metrics).groupby(
                ["experiment", "model"]
            )[["pr_auc", "f1", "precision", "recall", "ece_10_bins", "brier_score"]]
            .mean().round(5).to_dict(orient="index").items()
        },
        "seed_variation_min_max_std": variation.to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metrics to {OUT_METRICS}")
    print(pd.DataFrame(all_metrics).groupby(["experiment", "model"])[["pr_auc", "f1", "recall"]].mean().round(3))


if __name__ == "__main__":
    main()
