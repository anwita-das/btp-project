# Trust benchmark reproducibility

## Environment used

- Python 3.10
- NumPy 2.2.6
- pandas 2.3.3
- XGBoost 3.2.0, CPU `hist` method, 2 threads
- On Apple Silicon/macOS, XGBoost may require the OpenMP runtime: `brew install libomp`.
- No GPU, PyTorch, PyG, or SUMO is needed for these baselines.

Create an isolated Python 3.10 environment and install the pinned dependencies:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-trust.txt
```

## End-to-end benchmark commands

Run from the repository root after the existing data and graph files are present:

```bash
.venv/bin/python prepare_message_table.py
.venv/bin/python generate_synthetic_attacks.py
.venv/bin/python prepare_point_in_time_features.py
.venv/bin/python create_chronological_splits.py
.venv/bin/python run_trust_baselines.py
.venv/bin/python audit_attack_shortcuts.py
.venv/bin/python make_paper_figures.py
```

The experiment uses attack seed `20261204`, receive-time seed `20261203`, and model seeds `11, 23, 37`. XGBoost thresholds are selected to maximize F1 on validation only and then applied to test. Leave-one-attack-type-out experiments are run for each of the five attack types; each test set contains only benign and the designated held-out attack.

## Outputs

- `data/wzdx_temporal_audit.json`: temporal data audit.
- `data/wzdx_message_baseline.csv`: clean messages with separate truth/reported payloads.
- `data/wzdx_synthetic_attack_messages.csv`: generated attack messages and labels.
- `data/wzdx_point_in_time_features.csv`: predictors plus separate labels.
- `data/wzdx_model_splits.csv`: model features, labels, and split metadata.
- `data/trust_baseline_metrics.csv`: per-seed test metrics.
- `data/trust_baseline_attack_recall.csv`: per-seed attack recall.
- `data/trust_baseline_calibration.csv` and `.svg`: calibration-bin data and plot.
- `data/trust_baseline_summary.json`: averages, versions, parameters, and SHA-256 of the split input.
- `data/trust_shortcut_audit.json`: checks ID/label/truth leakage, missingness, class rates by category, row order, and split-group integrity.
- `data/paper_*.svg`: vector PR curves, confusion matrices, feature ablation, and per-attack recall figures.
- `data/trust_bootstrap_pr_auc_ci.csv`: 1,000 source-event-group bootstrap confidence intervals, including paired graph-minus-message differences.

Do not include `event_id`, `split_group_id`, split labels, attack labels/families/parameters, or any `truth_*` column in model input. Treat all performance as synthetic-benchmark performance.
