# Research plan after baseline trust models

## Before writing the results section (current)

1. Regenerate attacks, point-in-time features, event-group splits, models, shortcut audit, and figures using the commands in `TRUST_BENCHMARK_RUNBOOK.md` and the pinned `.venv` environment.
2. Inspect feature-group ablations, individual-seed variation, per-attack recall, and calibration. Report means, ranges, and group-bootstrap intervals; do not select a model using test results.
3. Report each leave-one-attack-type-out test using only its designated held-out attack and benign rows. Test prevalence differs from training by construction; state this for every type.
4. Review shortcut audit findings and attack plausibility with the supervisor/domain reviewers. The automated audit checks IDs, row order, missingness, category rates, truth fields, labels, and split groups; human review is still needed for transformation artifacts.
5. Keep the model claim conservative: compare neighborhood attribute-consistency features against message-only baselines, and report if graph context does not help reliably.

## Step 8: report and lightweight prototype

- Write a methods/results report describing provenance, reconstructed temporal semantics, synthetic attack design, split dates, model inputs, CPU environment, and limitations.
- Include the chronological benchmark and all five isolated unseen-attack results, feature ablations, per-attack recall, calibration, seed ranges, and paired group-bootstrap intervals.
- Use the paper-ready SVG curves, confusion matrices, ablations, per-attack recall, and calibration plots under `data/`. Add a small map notebook only if it explains example trust scores; a production dashboard is out of scope.
- State that risk prediction is future work until an independent risk target is sourced. Do not infer traffic risk from synthetic trust labels.
- Finish the methods/results prose in `CONFERENCE_MILESTONE_DRAFT.md`, check all counts against the final regenerated outputs, and adapt to the university/conference template.

## Later extensions (only if time and data allow)

1. Obtain real message update/version timestamps and add sequential replay, delay, expiry, and out-of-order scenarios.
2. Seek independently measured traffic outcomes (speed, travel time, queues, or crashes). Define a risk target before modeling; keep it separate from trust labels and trust inputs.
3. Validate attack realism with transportation/security domain review and, if possible, external real incident examples.
4. Consider a temporal GNN only after point-in-time baselines and data history justify it. GPU and SUMO are not prerequisites for the current benchmark.
