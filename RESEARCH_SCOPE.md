# Research scope: synthetic WZDx message trust benchmark

## Current research objective

Evaluate whether spatial context from nearby work-zone events improves detection of manipulated WZDx messages, compared with message-only baselines. The prediction unit is one message per event. Labels are synthetic, so conclusions apply to the attack generator and do not establish real-world trust detection.

## In scope for the current BTP milestone

- Reproducible audit of the cleaned event data and reconstructed daily event graph.
- One-message-per-event benchmark with clean `truth_*` values separated from model-visible `reported_*` fields.
- Five single-message attack types: location spoofing, false lane-closure proxy, incorrect-restriction proxy, timestamp manipulation, and false work zone. Parameters are seeded and randomized.
- Point-in-time features recomputed from attacked reported values and reported-value graph relationships at synthetic receive time, including neighbor attribute agreement.
- Rule, message-only XGBoost, graph-augmented XGBoost, and feature-group ablations.
- Chronological event-group evaluation plus leave-one-attack-type-out evaluations for all five attack types.
- PR-AUC primary metric; F1, precision/recall, per-attack recall, Brier score, 10-bin ECE and calibration plots as supporting metrics.
- Lightweight notebook visualization may be added if time permits.

## Deferred / future work

- **Traffic-risk prediction:** no independent measured outcome (traffic speed, delay, queue length, or crashes) is established in the current data. Do not train or claim risk prediction from a circular label derived from model inputs. Add it only after an independent defensible target is obtained and approved by the supervisor.
- Multi-message replay, delay, expired-reuse, and out-of-order attacks: require explicit message-version and delivery sequences.
- SUMO, GPU-specific models, authentication/PKI, and a full dashboard.
- Real-attack validation: requires labeled real malicious or faulty WZDx messages.

## Temporal data limitation

The repository has 1,128 daily snapshots from 2024-11-19 through 2027-12-21. `build_temporal_graph.py` reconstructs event activity from planned `[start_time, end_time)` validity intervals and includes an edge when both events are active during a daily interval. These are not live polling history or message versions. Receive times are seeded synthetic samples within event intervals, not observed transmission times.

## Leakage and evaluation rules

- Model inputs may use only reported payload values and graph context available at the synthetic receive time.
- Never include `truth_*`, event IDs, labels, attack parameters, split metadata, or full-lifetime/future summaries in model inputs.
- Recompute derived values and spatial neighborhood after every reported-value mutation.
- Split by source event group using the clean source start date; a group may not cross splits.
- Tune decision thresholds on validation only. Do not use test outcomes to choose a threshold or model.
- For unseen attack generalization, report false-work-zone messages versus benign messages separately, not a mixed test score containing familiar attacks.

## Data caveat

The current source has no update timestamp, lane count, closed-lane count, speed limit, or real restriction field. The lane-closure and restriction attacks therefore alter available fields as named proxies. They must not be described as direct attacks on unavailable source fields.
