# Point-in-time trust assessment for WZDx work-zone messages

**Working conference-milestone draft — preliminary synthetic-benchmark results**

## Abstract

Connected and automated transportation systems may consume work-zone messages that are stale, inconsistent, or manipulated. This milestone builds a reproducible, CPU-scale benchmark for detecting synthetically manipulated Work Zone Data Exchange (WZDx) messages and tests whether point-in-time spatial context improves detection beyond message attributes. Using 4,181 source events and daily graph snapshots reconstructed from event validity intervals, we generate one-message-per-event examples with five single-message attack types, event-group chronological splits, and leave-one-attack-type-out evaluations. Three-seed XGBoost experiments found mean PR-AUC 0.539 for message-only and 0.566 for graph-augmented models on the chronological test; a paired source-event-group bootstrap estimated graph-minus-message PR-AUC of 0.024 (95% interval: -0.015 to 0.065). The simple consistency-rule baseline reached PR-AUC 0.480. Across the five unseen-attack tests, full graph-augmented models did not show consistent gains. The results do not establish a reliable graph-feature improvement. Because attacks and receive times are synthetic and no independent real attack or traffic-risk labels are available, results measure performance on the designed benchmark rather than real-world trustworthiness. Traffic-risk prediction is left as future work.

## 1. Research objective and contribution

This study evaluates whether spatial neighborhood features improve classification of manipulated WZDx work-zone messages under chronological evaluation and five held-out attack scenarios. Its milestone contribution is a documented, reproducible benchmark and an analysis of generalization and feature-group value. It does not claim a new GNN architecture or validation against real malicious messages.

## 2. Data and temporal semantics

The repository contains 4,181 cleaned event records, a static event-proximity graph with 44,434 edges, and 1,128 daily snapshots from 2024-11-19 to 2027-12-21. Inspection of `build_temporal_graph.py` shows that a node is active when its planned event interval overlaps a UTC day and an edge is active when both events overlap that day. The snapshots are reconstructed from planned validity intervals, not live polling or message-version history. The benchmark uses synthetic receive times sampled within event validity intervals; they are not observed transmission timestamps.

As of 2026-12-03, 1,210 source events have planned end dates after the current date, 153 have planned start dates after it, and only two end more than 365 days in the future. These are future-planned intervals in the source, not evidence of live messages observed through 2027. The source does not include update timestamps, lane counts, closed-lane counts, speed limits, or independent traffic outcomes. Lane-closure and restriction attacks therefore modify available categorical fields as explicitly named proxies.

## 3. Benchmark construction

The benchmark contains 4,295 message rows, including 570 malicious rows (13.3%) and 114 fabricated false-work-zone messages. The remaining attacks are location spoofing, vehicle-impact/lane-closure proxy mutation, work-zone-type/restriction proxy mutation, and timestamp manipulation. Attack parameters are seeded and randomized. For the categorical proxy attacks, sampling was constrained to reduce marginal-category shortcuts; feature audit results should still be interpreted as descriptive rather than proof that all attack artifacts have been removed.

Features are recomputed from the reported message payload. Spatial neighbors are recomputed at synthetic receive time within 500 m using only other messages already received and active under their reported intervals. Clean truth fields, event identifiers, labels, attack metadata, split metadata, and full-lifetime summaries are excluded from model inputs. Missing values are not used as an attack marker.

The primary split sorts source event groups by clean start date and assigns groups chronologically 70/15/15. Five separate holdout experiments each reserve one attack type; each test is restricted to that attack versus benign rows. The held-out tests have different attack prevalences from training because attack groups are deliberately reserved, so absolute metrics are not directly comparable with the primary test.

## 4. Models and evaluation

The CPU baselines are a transparent consistency-rule score, XGBoost on message attributes, and XGBoost with point-in-time graph features. Ablations use payload-only, temporal-only, message (payload plus temporal), graph-only, and full graph-augmented feature sets. XGBoost uses the histogram tree method with 180 boosting rounds and three seeds (11, 23, 37). Thresholds maximize validation F1 per seed/model and are then applied to the test set. PR-AUC is primary; supporting metrics are F1, precision, recall, per-attack recall, 10-bin expected calibration error, Brier score, and 1,000-replicate source-event-group bootstrap intervals.

## 5. Preliminary results

| Experiment / model | Mean PR-AUC (range across seeds) | Mean F1 |
|---|---:|---:|
| Chronological, test-prevalence reference (87/641 positives) | 0.136 (fixed) | — |
| Chronological, rule baseline | 0.480 (fixed rule) | 0.421 |
| Chronological, payload-only XGBoost | 0.261 (0.254–0.265) | 0.247 |
| Chronological, temporal-only XGBoost | 0.462 (0.460–0.464) | 0.467 |
| Chronological, message-only XGBoost | 0.539 (0.537–0.541) | 0.559 |
| Chronological, graph-only XGBoost | 0.160 (0.151–0.165) | 0.233 |
| Chronological, full graph-augmented XGBoost | 0.566 (0.564–0.568) | 0.551 |

On the chronological test, graph augmentation increased mean PR-AUC by about 0.027 relative to message-only features. The paired source-event-group bootstrap interval for graph-minus-message PR-AUC was -0.015 to 0.065, so the observed increase is uncertain. Each holdout test below contains only benign rows and the designated unseen attack; all other attack types are excluded from that test evaluation.

| Held-out attack | Training malicious prevalence | Evaluated test rows (attack prevalence) | Message-only PR-AUC | Full graph PR-AUC |
|---|---:|---:|---:|---:|
| Location spoofing | 10.7% | 695 (20.1%) | 0.200 | 0.198 |
| False lane-closure proxy | 10.6% | 661 (17.3%) | 0.156 | 0.152 |
| Incorrect-restriction proxy | 12.7% | 624 (9.8%) | 0.111 | 0.108 |
| Timestamp manipulation | 10.7% | 696 (20.3%) | 0.199 | 0.199 |
| False work zone | 11.2% | 749 (15.2%) | 0.326 | 0.288 |

For the false-work-zone holdout specifically, the evaluated test contains 114 held-out fabricated false work zones and 635 benign rows. Its prevalence (15.2%) differs from training (11.2%) because source/template groups are reserved as a unit. Its full graph PR-AUC (0.288) is below message-only (0.326); this does not support a graph-context benefit for this unseen attack. Paired graph-minus-message intervals include zero in all five attack holdouts. Threshold-selected F1 and recall were near zero for several XGBoost holdout models, even when PR-AUC exceeded prevalence, showing that validation thresholds did not transfer reliably.

The primary-test full graph model had mean 10-bin ECE 0.029 and Brier score 0.079; message-only had ECE 0.028 and Brier score 0.078. The rule baseline had mean ECE 0.150. At the validation-selected threshold, full-model mean recall was 0 for location spoofing, false lane-closure proxy, and incorrect-restriction proxy; 0.872 (range 0.769–0.923) for false work zones; and 1.000 for timestamp manipulation. Message-only had the same zero-recall categories, 0.897 (0.846–1.000) for false work zones, and 1.000 for timestamp manipulation. This attack-dependent result shows that aggregate scores conceal important failure modes. See the accompanying confusion matrix, per-attack, and calibration figures. Individual-seed results and ranges are preserved in `data/trust_baseline_metrics.csv` and `data/trust_baseline_summary.json`.

## 6. Limitations and validity

1. Malicious labels are generated by a simulator, not observed from real incidents. Models may learn properties of the attack construction.
2. The timeline is reconstructed from planned validity intervals. It cannot validate detection of replay, delay, expiry, or out-of-order message delivery.
3. Two attack categories are proxies for source fields that are unavailable. The benchmark does not simulate actual lane counts or speed-limit changes.
4. Chronological windows have different attack composition and prevalence. Thresholds selected on validation can fail after distribution shift, as observed in the unseen-attack test.
5. A small number of seeds and a single source dataset limit statistical certainty and external validity.
6. No independent traffic-risk target is available. Risk prediction is future work; trust labels must not be reused as risk labels.

## 7. Figures and artifacts

- `data/paper_pr_curves_chronological.svg`
- `data/paper_pr_curves_unseen_attack.svg` (false-work-zone holdout)
- `data/paper_pr_curves_holdout_*.svg` (other attack-type holdouts)
- `data/paper_confusion_matrices.svg`
- `data/paper_feature_ablations.svg`
- `data/paper_per_attack_recall.svg`
- `data/trust_baseline_calibration.svg`
- `data/trust_baseline_metrics.csv`
- `data/trust_baseline_attack_recall.csv`
- `data/trust_shortcut_audit.json`
- `data/trust_bootstrap_pr_auc_ci.csv`

## 8. Work needed before external submission

- Obtain supervisor approval for the synthetic trust-only milestone and proxy attack semantics.
- Have domain reviewers assess attack plausibility; revise and rerun if they find unrealistic perturbations.
- Add a statistical comparison plan and report confidence intervals with the final seed/split protocol.
- Consider a public benchmark release with data provenance and scripts, subject to source-data licensing and redistribution conditions.
- Add external or real fault/attack validation if available. Keep traffic-risk estimation deferred until an independent traffic-outcome target is sourced.
- Confirm the target conference’s format and claims requirements; this draft is a research milestone, not submission-ready prose.
- If the venue or supervisor requires a graph neural network, add a compact CPU GraphSAGE baseline under the exact same point-in-time features and splits; current experiments are rules and XGBoost, not a GNN. This dataset is small enough that a GPU is not required for that extension.
- For stronger external validity, acquire a second agency or region feed and independently reviewed attack scenarios before claiming broad deployment generalization. Treat these as added study work, not as established results.
