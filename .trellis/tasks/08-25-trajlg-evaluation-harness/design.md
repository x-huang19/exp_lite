# Design — TrajLG Unified Evaluation and Experiment Harness

## Components

### Common evaluator

A model adapter supplies a common batch result: probability/logit map, aligned target, valid mask, H0 flag, SNR, and optional scene/track metadata. The evaluator returns additive count/state objects. Only the final reducer computes ratios and summary statistics.

For tolerance metrics, precision-side matching counts predicted points that match a target within the frequency tolerance; recall-side matching counts target points matched by predictions. Denominators remain predicted and target counts respectively. Width and connected components are computed after the same threshold/post-processing used by exact metrics.

### Subset indexer

A versioned indexer derives SNR, scene/track, weak-visible, and reappearance membership from the manifest and per-sample metadata. Missing metadata produces an explicit `unavailable` field and fails formal readiness; it never silently falls back to all samples.

### Unified runner

The runner has separate phases for resolve, audit, train, evaluate, and summarize. Model-family adapters are restricted to construction/output normalization; datasets, callbacks, evaluator, artifact writing, and Trainer lifecycle are shared.

## Seed and Dataset Contract

- `data_seed=20260724` identifies the frozen semantic-v3 population.
- `model_seed` initializes model/training randomness and is never used to select validation data.
- P1 uses model seed `7777`; P4 uses `6`, `42`, and `7777`.
- The manifest content hash is authoritative. `generator_commit=unknown` is recorded as a provenance limitation, not filled heuristically.

## Protocol State Machine

- P1/P2: fixed `-20 dB`, five epochs; optional bounded extension is a separate recorded state.
- P4 epochs 0-14: five fixed stages in the declared order, three epochs each.
- P4 epochs 15-26: mixed `[-28,-19]` for 12 epochs.
- The runner asserts `max_epochs=27`, records stage transitions, and keeps validation fixed.

## Compatibility

Existing metric names may be emitted as aliases for dashboards. They must point to the authoritative global values and be labeled with evaluator version. Historical summaries are imported only into a separate reference section.

## Likely Files

- `src/task/LineSpecDetec.py`
- `src/metrics/freq_line_diagnostics.py`
- `src/train.py`
- `src/callbacks/new_simulation_curriculum.py`
- a shared runner under `scripts/`
- BiEG/TrajLG/FreqLine configs and focused evaluator/runner/curriculum tests

## Failure and Rollback

Raw additive counts are persisted so derived-metric bugs can be corrected without retraining. Runner changes and metric changes should remain independently reviewable. A parity failure blocks screening.
