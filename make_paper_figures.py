"""Generate vector paper figures and group-bootstrap PR-AUC intervals.

Uses only Python, NumPy, and pandas; SVG output remains vector for editing.
Run after run_trust_baselines.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PRED_PATH = DATA / "trust_baseline_predictions.csv"
METRICS_PATH = DATA / "trust_baseline_metrics.csv"
RECALL_PATH = DATA / "trust_baseline_attack_recall.csv"
COLORS = {"rule": "#595959", "xgboost_payload_only": "#d55e00",
          "xgboost_temporal_only": "#cc79a7", "xgboost_message": "#0072b2",
          "xgboost_graph_only": "#009e73", "xgboost_graph": "#e69f00"}


def ap(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    if not ys.sum():
        return float("nan")
    precision = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / ys.sum())


def start_svg(title: str, width: int, height: int) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">{title}</text>']


def finish(path: Path, parts: list[str]) -> None:
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def draw_pr_curves(pred: pd.DataFrame, experiment: str, filename: str) -> None:
    frame = pred[pred.experiment == experiment]
    width, height = 760, 620
    parts = start_svg(f"Precision–recall curves: {experiment.replace('_', ' ')}", width, height)
    ox, oy, plot_w, plot_h = 90, 65, 600, 450
    parts.append(f'<path d="M {ox} {oy} V {oy+plot_h} H {ox+plot_w}" fill="none" stroke="#222"/>')
    for tick in range(0, 11, 2):
        x = ox + plot_w * tick / 10
        y = oy + plot_h - plot_h * tick / 10
        parts.append(f'<text x="{x}" y="{oy+plot_h+20}" text-anchor="middle" font-family="Arial" font-size="11">{tick/10:.1f}</text>')
        parts.append(f'<text x="{ox-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{tick/10:.1f}</text>')
    for model, group in frame.groupby("model"):
        agg = group.groupby(["event_id", "attack_type", "split_group_id", "is_malicious"], as_index=False).probability.mean()
        y = agg.is_malicious.to_numpy(dtype=int)
        scores = agg.probability.to_numpy(float)
        thresholds = np.linspace(1.0, 0.0, 101)
        pts = []
        for threshold in thresholds:
            positive = scores >= threshold
            tp = int((positive & (y == 1)).sum())
            fp = int((positive & (y == 0)).sum())
            fn = int((~positive & (y == 1)).sum())
            precision = tp / (tp + fp) if tp + fp else 1.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            pts.append(f"{ox+recall*plot_w:.2f},{oy+plot_h-precision*plot_h:.2f}")
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{COLORS.get(model, "#000")}" stroke-width="2"/>')
    prevalence = float(frame.groupby("event_id").is_malicious.first().mean())
    ybase = oy + plot_h - prevalence * plot_h
    parts.append(f'<path d="M {ox} {ybase} H {ox+plot_w}" stroke="#999" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{ox+plot_w/2}" y="{oy+plot_h+48}" text-anchor="middle" font-family="Arial" font-size="13">Recall</text>')
    parts.append(f'<text x="22" y="{oy+plot_h/2}" transform="rotate(-90 22 {oy+plot_h/2})" text-anchor="middle" font-family="Arial" font-size="13">Precision</text>')
    for i, model in enumerate(frame.model.unique()):
        x = 85 + (i % 3) * 220
        y = 595 + (i // 3) * 18
        parts.append(f'<line x1="{x}" y1="{y-4}" x2="{x+20}" y2="{y-4}" stroke="{COLORS.get(model, "#000")}" stroke-width="3"/><text x="{x+26}" y="{y}" font-family="Arial" font-size="11">{model}</text>')
    finish(DATA / filename, parts)


def confusion_figure(pred: pd.DataFrame) -> None:
    frame = pred[pred.experiment == "chronological"]
    models = ["xgboost_message", "xgboost_graph"]
    parts = start_svg("Chronological test confusion matrices", 700, 390)
    for panel, model in enumerate(models):
        g = frame[frame.model == model].groupby(["event_id", "split_group_id", "attack_type", "is_malicious"], as_index=False).agg(
            probability=("probability", "mean"), threshold=("threshold", "mean"))
        y = g.is_malicious.to_numpy(int)
        p = (g.probability.to_numpy() >= g.threshold.to_numpy()).astype(int)
        cm = [[int(((y == 0) & (p == 0)).sum()), int(((y == 0) & (p == 1)).sum())],
              [int(((y == 1) & (p == 0)).sum()), int(((y == 1) & (p == 1)).sum())]]
        ox, oy, cell = 100 + panel * 330, 90, 100
        parts.append(f'<text x="{ox+cell}" y="65" text-anchor="middle" font-family="Arial" font-size="14">{model}</text>')
        for i in range(2):
            for j in range(2):
                count = cm[i][j]
                color = "#d9ead3" if i == j else "#f4cccc"
                x, y0 = ox + j * cell, oy + i * cell
                parts.append(f'<rect x="{x}" y="{y0}" width="{cell}" height="{cell}" fill="{color}" stroke="white"/>')
                parts.append(f'<text x="{x+cell/2}" y="{y0+cell/2+6}" text-anchor="middle" font-family="Arial" font-size="22">{count}</text>')
        parts.append(f'<text x="{ox+cell}" y="{oy+2*cell+25}" text-anchor="middle" font-family="Arial" font-size="12">Predicted: benign                 malicious</text>')
    parts.append('<text x="350" y="360" text-anchor="middle" font-family="Arial" font-size="12">Rows: actual benign (top), malicious (bottom); columns: predicted class</text>')
    finish(DATA / "paper_confusion_matrices.svg", parts)


def ablation_figure(metrics: pd.DataFrame) -> None:
    g = metrics[metrics.experiment == "chronological"].groupby("model").pr_auc.agg(["mean", "min", "max"]).reset_index()
    order = ["rule", "xgboost_payload_only", "xgboost_temporal_only", "xgboost_message", "xgboost_graph_only", "xgboost_graph"]
    g["order"] = g.model.map({m:i for i,m in enumerate(order)})
    g = g.sort_values("order")
    parts = start_svg("Feature-group ablation: chronological test PR-AUC", 900, 450)
    ox, oy, pw, ph = 100, 60, 750, 300
    parts.append(f'<path d="M {ox} {oy} V {oy+ph} H {ox+pw}" fill="none" stroke="#222"/>')
    for tick in range(0, 11, 2):
        y = oy + ph - tick/10*ph
        parts.append(f'<text x="{ox-12}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{tick/10:.1f}</text>')
    bw = 75
    for i, row in g.reset_index(drop=True).iterrows():
        x = ox + 25 + i*120
        y = oy + ph - row["mean"]*ph
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{row["mean"]*ph}" fill="{COLORS.get(row.model, "#000")}"/>')
        parts.append(f'<path d="M {x+bw/2} {oy+ph-row["min"]*ph} V {oy+ph-row["max"]*ph}" stroke="#111" stroke-width="2"/>')
        label = row.model.replace("xgboost_", "").replace("_", " ")
        parts.append(f'<text x="{x+bw/2}" y="{oy+ph+22}" text-anchor="middle" font-family="Arial" font-size="10">{label}</text>')
        parts.append(f'<text x="{x+bw/2}" y="{y-7}" text-anchor="middle" font-family="Arial" font-size="10">{row["mean"]:.3f}</text>')
    parts.append(f'<text x="{ox+pw/2}" y="425" text-anchor="middle" font-family="Arial" font-size="12">Error bars show min–max across three seeds</text>')
    finish(DATA / "paper_feature_ablations.svg", parts)


def attack_recall_figure(recall: pd.DataFrame) -> None:
    frame = recall[(recall.experiment == "chronological") & recall.model.isin(["xgboost_message", "xgboost_graph"])]
    means = frame.groupby(["attack_type", "model"]).recall.mean().unstack(fill_value=0)
    attacks = list(means.index)
    parts = start_svg("Per-attack recall: chronological test", 900, 450)
    ox, oy, pw, ph = 90, 60, 760, 300
    parts.append(f'<path d="M {ox} {oy} V {oy+ph} H {ox+pw}" fill="none" stroke="#222"/>')
    for tick in range(0, 11, 2):
        y = oy + ph - tick/10*ph
        parts.append(f'<text x="{ox-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{tick/10:.1f}</text>')
    group_w = pw/len(attacks)
    for i, attack in enumerate(attacks):
        for j, model in enumerate(["xgboost_message", "xgboost_graph"]):
            val = float(means.loc[attack, model])
            x = ox + i*group_w + 25 + j*40
            h = val*ph
            parts.append(f'<rect x="{x}" y="{oy+ph-h}" width="32" height="{h}" fill="{COLORS[model]}"/>')
            parts.append(f'<text x="{x+16}" y="{oy+ph-h-4}" text-anchor="middle" font-family="Arial" font-size="9">{val:.2f}</text>')
        label = attack.replace("_proxy", "").replace("_", " ")
        parts.append(f'<text x="{ox+i*group_w+group_w/2}" y="{oy+ph+20}" text-anchor="middle" font-family="Arial" font-size="9">{label}</text>')
    parts.append('<rect x="300" y="415" width="12" height="12" fill="#0072b2"/><text x="318" y="425" font-family="Arial" font-size="11">message-only</text><rect x="430" y="415" width="12" height="12" fill="#e69f00"/><text x="448" y="425" font-family="Arial" font-size="11">graph-augmented</text>')
    finish(DATA / "paper_per_attack_recall.svg", parts)


def bootstrap_ci(pred: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(314159)
    rows = []
    for (experiment, model), group in pred.groupby(["experiment", "model"]):
        data = group.groupby(["event_id", "split_group_id", "is_malicious"], as_index=False).probability.mean()
        y = data.is_malicious.to_numpy(int)
        p = data.probability.to_numpy(float)
        groups = data.split_group_id.unique()
        memberships = {g: np.flatnonzero(data.split_group_id.to_numpy() == g) for g in groups}
        values = []
        for _ in range(1000):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            ix = np.concatenate([memberships[g] for g in sampled])
            value = ap(y[ix], p[ix])
            if np.isfinite(value):
                values.append(value)
        rows.append({"experiment": experiment, "model": model,
                     "bootstrap_replicates": len(values), "pr_auc_mean": float(np.mean(values)),
                     "pr_auc_ci_2_5": float(np.quantile(values, .025)),
                     "pr_auc_ci_97_5": float(np.quantile(values, .975))})
    for experiment in pred.experiment.unique():
        subset = pred[pred.experiment == experiment]
        pair = {}
        for model in ["xgboost_message", "xgboost_graph"]:
            part = subset[subset.model == model].groupby(
                ["event_id", "split_group_id", "is_malicious"], as_index=False
            ).probability.mean()
            pair[model] = part
        msg, graph = pair["xgboost_message"], pair["xgboost_graph"]
        keys = ["event_id", "split_group_id", "is_malicious"]
        merged = msg.merge(graph, on=keys, suffixes=("_message", "_graph"), validate="one_to_one")
        groups = merged.split_group_id.unique()
        members = {g: np.flatnonzero(merged.split_group_id.to_numpy() == g) for g in groups}
        y = merged.is_malicious.to_numpy(int)
        p_message = merged.probability_message.to_numpy(float)
        p_graph = merged.probability_graph.to_numpy(float)
        deltas = []
        for _ in range(1000):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            ix = np.concatenate([members[g] for g in sampled])
            deltas.append(ap(y[ix], p_graph[ix]) - ap(y[ix], p_message[ix]))
        rows.append({"experiment": experiment,
                     "model": "paired_graph_minus_message_delta",
                     "bootstrap_replicates": len(deltas),
                     "pr_auc_mean": float(np.mean(deltas)),
                     "pr_auc_ci_2_5": float(np.quantile(deltas, .025)),
                     "pr_auc_ci_97_5": float(np.quantile(deltas, .975))})
    return pd.DataFrame(rows)


def main() -> None:
    pred = pd.read_csv(PRED_PATH, low_memory=False)
    metrics = pd.read_csv(METRICS_PATH)
    recall = pd.read_csv(RECALL_PATH)
    ci = bootstrap_ci(pred)
    ci.to_csv(DATA / "trust_bootstrap_pr_auc_ci.csv", index=False)
    draw_pr_curves(pred, "chronological", "paper_pr_curves_chronological.svg")
    draw_pr_curves(pred, "holdout_false_work_zone", "paper_pr_curves_unseen_attack.svg")
    for attack in ["location_spoofing", "false_lane_closure_proxy",
                   "incorrect_restriction_proxy", "timestamp_manipulation"]:
        draw_pr_curves(pred, f"holdout_{attack}", f"paper_pr_curves_holdout_{attack}.svg")
    confusion_figure(pred)
    ablation_figure(metrics)
    attack_recall_figure(recall)
    print("Wrote paper figures and cluster-bootstrap PR-AUC intervals under data/.")


if __name__ == "__main__":
    main()
