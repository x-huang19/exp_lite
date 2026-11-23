# Fixed-frequency readout + local position supervision

2026-10-26. Parent writer: current chat. Base exp d2052f5. One authorized training,
no further experiment. DO_NOT_RELAUNCH: YES. The user explicitly authorizes this
test without requiring clean single-frame input peaks; the earlier preparation
report remains historical evidence, not the admission criterion for this job.

Hypothesis: local frequency supervision improves weak-line detection and location
under low SNR/strong neighbors without extra lines in true absence.

## Unique treatment

`L = L_original + 0.005 Lpos`. Original asymmetric focal, pixel-mean local BCE
(weight0.05), network, fixed readout and data retained. No line balancing. The
independent `model.loss.position` option defaults false, weight0.005, radius1Hz.
Lpos is the existing independent-window sigmoid-mass centroid squared Hz error,
mean within each eligible line then across lines. Its full mask skips physical
support overlap(distance<=2Hz), off/unknown/boundary, truncated/invalid windows,
out-of-band/fewer-than-two-bin positions and absent positive target cells.
Training and offline strata call the same mask builder. No full-frequency
softmax, other-line negatives, extra head or inference GT.

## Matched controls and necessary checks

Reuse saved fixed initial_state.pt, not seed alone. Exact model tensor identity,
11,424,600 parameters. Original terminal last checkpoint epoch26/step36450 and all
prediction caches retained. Seed42, batch4,12workers,16-bit training, AdamW3e-5,
same StepLR/curriculum,5400samples per epoch,27epochs/36450steps. Compare all27
actual data-order records to matched-fixed. Original fixed recovery discarded
some unsaved work after epoch0; report that old engineering cost separately.
Frozen network/data/optimizer code unchanged; only wrapper metadata and loss
entry points differ. Old frozen loss/logs/gradients equal with option disabled.
34focused tests passed/1existing GPU skip. No optimizer preflight run.

hx4 /workplace/conda/bin/python, A40 GPU5 only. GPU4 and unrelated jobs protected.
Run: `runs/trajectory_feasibility_20261023/position_supervision_20261026/`.
Source, resolved config and protocol frozen before launch. Actual PID/PGID,
command and start time in launch/status records; startup checks verify finite
loss/gradients, parameter update, initialization, data and memory. Persist full
model/optimizer/scheduler/scaler/RNG checkpoint. No automatic restart.

## Evaluation fixed before training

Always last, epoch26/step36450. Original validation600/120pair: same10000-bin
conservative quantile FAR<=0.001 rule, smallest admissible edge and strict>tie.
Baseline0.7927 frozen; treatment independently calibrated before dev-test. Same
v4 evaluator and one-to-one2Hz matching; no widened tolerance. New dev-test and
old-distribution regression each600/120pair; no independent test claim.

Pair-equal B/C weak recall, common matched weak MAE, unmatched fraction, target
and strong-neighbor retention, dual retention/interference proxy, D false-fill,
H0 scene alarm, actual background pixel FAR, matched peak width. Report covered
and skipped weak frames using full actual mask, preserving both in overall
denominators. Coverage must be measured on weak frames, not reused global77.87%.
Pair bootstrap95% percentile intervals,10000resamples/seed20261026; one training
seed supports feasibility only. No frame independence claim.

Figures: first pair with maximum weak-recall improvement, first with maximum
decrease, then first unchanged pair; ties follow manifest order. Include B/C/D
input and both probability maps/threshold detections. Never choose checkpoint,
threshold, scope or data from these figures. Analysis uses cached predictions.

Only joint weak-detection/location gain without false-fill/neighbor/FAR tradeoff
supports candidate. MAE-only gain is localization-only. No gain means negative
result and stop candidate, no weight/module/seed/second training. Finish one
comparison, save table/figures/costs/limitations, then stop.
