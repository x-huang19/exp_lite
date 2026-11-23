# Trajectory feasibility — execution checkpoint

Parent writer: this chat. Date: 2026-10-23 Asia/Shanghai.
DO_NOT_RELAUNCH: YES

## Scope and initial audit

- User baseline: `4cea55f9fe23a38bbd80d91e9c536134f4c313fc`, clean `exp` in
  `/data/home/huangxian/exp_lite`. The durable cds checkout is independent,
  `exp` at `e2d2647`, with pre-existing uncommitted diagnostic/CAU/real-data work.
  Work here follows MIGRATION.md; preserve both histories and all prior changes.
- hx4 process/GPU inspection: no exp_lite training/coordinator processes; all
  GPUs idle. Existing continuation 2807967 terminated with
  `V4_MAINLINE_CAU_seed42 training failed; no automatic restart`.
- Original A2/A2-S seed42 terminal status, checkpoint and evaluation exist.
  No no-corr artifact found under either run root; location requested from user.
  Never manufacture a completed no-corr row or start a replacement.
- Reuse existing metadata/entropy/physical-origin fixes. Extract their common
  target builder without changing forward or loss targets. Disclose the
  already-existing legal-edge target renormalization separately from 4cea55f.
- Frozen-model diagnostics: first three validation pair_ids, B/C/D plus A/H0
  references; identical frozen thresholds; decoder residual removal is an
  offline causal probe only. One fixed-batch timing, no optimizer/training.
- Correct compact local_bump in a versioned opt-in data supplement; preserve
  old simulation streams/distribution and short 1/2/4-frame events.
- Select at most one core change only after the audit. Stop A2-S expansion if
  correct correspondence does not improve detection. No multi-seed/sweep/CAU work.

## Next action

STRICT-19 2026-11-04: user requested all 19 pairs/69 source-separable query-lags
from the previously frozen validation metadata coverage, fixed shared33 and
validation threshold .8059, original vs offset0 with original lag weights.
HEAD 6f6fef7, clean exp, podID4 A100 initially idle. Prior p2/p15 exact same
query/checkpoint and intervention results must be reused; new model forwards
only for remaining selected samples. No training, model/loss/data changes or
threshold tuning. New run: runs/trajectory_feasibility_20261023/
strict19_offset_evidence_20261104/. Lock manifest and 69 lag identities before
new predictions. Report pair-weighted weak/strong/off and per-lag rankings;
exclude overlap and invalid boundaries, retain global-output caveat. Save
source/config/checkpoint/cache identity and DO_NOT_RELAUNCH: YES.
Locked selection.json SHA256 67da4aaabaeb1baae2320f90706cef078471e2dc8b84d67d534bb7bed40acad7:
19 pairs, 69 lag rows; p2/p15 (10 samples) reuse prior validated predictions,
17 new pairs/85 samples in 31 cache batches. Generic replay now filters reused
samples and verifies prior checkpoint/config/threshold/cache hashes and query
coordinates. Coordinate, support and empty-lag tests 3 passed. Planned launch:
podID4 single free A100, UID20240803, FP32 eval/no_grad;
python scripts/trajectory_read_evidence.py replay <formal/shared> <strict19>.
Expected launch.json, partial/*.pt, evidence.json, event_logits.pt, complete.json;
log replay.log. No model changes. DO_NOT_RELAUNCH: YES.
Launched pod huangxian-4-5877c47f64-gttbr A100 GPU1 UUID
GPU-ea8dd964-6710-1c7d-81c4-75d9166fa840 PID/PGID 174978; source snapshots
replay_source.py and analysis_source.py in output directory.
Initial replay exited at batch 0011: filtering to a smaller batch produced
cache-logit max difference .00085354, and the identity guard stopped it before
that batch's intervention. Batch 0010 passed and is saved in partial/0010.pt;
p2/p15 prior evidence also remains intact. Fix: restore original four-sample
batch shape for all remaining batches, emit only selected unreused samples,
and resume with the saved 0010 partial; never repeat its model forward. Keep
the failure log and launch identity. New resume_source.py SHA256
64fd757b9cfa74d65ca47bee2f3be907fe9ce67506cd05efbe809e075d1f0ab3.
Planned one guarded `resume` on fresh free podID4 A100, output resume_launch.json,
resume.log and the original terminal files; DO_NOT_RELAUNCH: YES.
Resumed on podID4 GPU1 UUID GPU-ea8dd964-6710-1c7d-81c4-75d9166fa840,
PID/PGID 175279, retaining 0010 and prior p2/p15 results.
Completed: 95 events/380 lag rows, 31 successful batch forwards including
retained 0010, p2/p15 reused, complete.json. Next run CPU-only strict 69-row
classification and pair-weighted outcomes; preserve original failure log.
CPU-only summary completed: exactly the prelocked 19 pairs/69 strict lag rows
retain all-active-line separability. In 4/8/16/32s, best same Q/K score exceeds
best neighbor in 7/18, 6/18, 6/17, 7/16; highest-scoring candidate classes
(same/neighbor/other) are 4/8/6, 2/8/8, 5/7/5, 4/8/4 respectively. Per-pair
original-lag-weighted same-minus-neighbor probability mass mean -.00822,
pair bootstrap 95% CI [-.04531,.02425], 9/19 pairs positive; selected strict
lags only, no renormalization or physical source purity claim.
Original vs offset0 pair-weighted: B weak 0->0; C weak .1579->.1579 (10/57
frames, 4 confirmed/6 ambiguous); confirmed C and confirmed both .0526->.0526;
C neighbor during weak .6974->.6974; active neighbor .64083->.64021; D off
0/57->0/57; H0 1/19->1/19; pair-weighted background FAR .00067948->.00071852,
delta CI [.00000381,.00010079], 175 of 234 additional background false pixels
from p16. Subset-selected bootstrap does not establish generalization or seed
uncertainty. Weak and both hits unchanged for every pair, so bootstrap zero
width is a sample fact rather than proof of equivalence. Full-map intervention
includes boundary/spatial coupling and retains other temporal pathways.
All 31 successful batch cache and identity replays have max error zero, fixed
drift/value/lag/confidence; 1 prior failed batch was retried in original batch
shape and one already-successful partial retained. Details and paired logits
for 95 events are in strict_paired_results_final.json, summary.json, launch and
resume logs under the independent run. Ranking source SHA256
adad0440f144b50f47eeea682fb9b78c0f7997fa77cedb846034a5cc9ba5df04.
No additional training, tuning or forwards. Next: use this evidence to decide
one correspondence-focused change; inference intervention alone neither
establishes V provenance nor proves learned correspondence causes recall loss.

OFFSET EVIDENCE 2026-11-03: user authorized one validation-only, frozen
shared33 offset0 intervention; HEAD 6eaa5fd, clean exp, prior pair results
complete. podID4 A100s initially idle, no compute processes. Use only A100;
no training, model/loss/data change, or other resource fallback. Coordinates:
feature stride 4 frames x 2 Hz; positive lag samples future, positive offset
higher frequency. Before logits, select at most six distinct validation pairs
using actual weak center/metadata and predefined separable rising/falling/static,
overlap, unreachable and time-boundary buckets; include A/B/C/D/H0 per pair.
Output runs/trajectory_feasibility_20261023/offset_evidence_20261103/.
Record geometry with source activity and overlapping supports; do not treat
feature cell support as physical identity. Selection, coordinate tests and one
bounded replay completed; no threshold tuning. DO_NOT_RELAUNCH: YES.
Metadata-only selection complete: p15 rising, p6 falling, p2 near-static, p1
support-overlap, p3 temporal boundary; A/B/C/D/H0, 25 samples, 8 validation
batches. Candidate pool pair counts 8/10/55/35/0 unreachable/9 boundary;
query center must be active and weak, 2Hz triangular support is a proxy.
Coordinate direction and masked-empty-lag tests both pass.
Replay launch contract: podID4 A100 GPU1, UID20240803, FP32 eval/no_grad,
python scripts/trajectory_read_evidence.py replay <formal/shared> <offset_evidence>;
8 preselected cached batches, one model forward each and one offset0 mixer/
decoder replay, unchanged lag/confidence/V, frozen shared validation threshold.
Source saved as analysis_source.py SHA256 4421d12e2c735c9f2db329bf8b704f5edae4ffad3dfb55328c34d442662e4be3;
selection SHA256 6021306d8fa83831f9bdee624733e51811171a2376ffe53b7cdf182926191806.
Expected launch.json, partial/<batch>, evidence.json, event_logits.pt and
complete.json; log replay.log. Preserve all, DO_NOT_RELAUNCH: YES.
Launched pod huangxian-4-5877c47f64-gttbr GPU1
GPU-ea8dd964-6710-1c7d-81c4-75d9166fa840, PID/PGID 59562; completed in 12.15s,
8 model forwards, 25 events/100 lag rows. All cached and identity logits match
exactly; drift, value, lag logits and confidence held unchanged. No gradients.
Each batch saved independently. Launch records checkpoint, config and cache
hashes, shared/fixed thresholds .8059/.8085. On 20 C query-lags, 13 are in
common full-frequency support, 4 frequency-edge and 3 time-invalid. Within
common support 8 lag rows in two pairs are strictly source-separable, 4 overlap
and 1 partially overlaps after all active tracks are considered. In the 8 strict
rows, same-only mass exceeds neighbor-only in 6; the highest score is same in
4, neighbor in 1, and other/unassigned in 3. Original lag weights are unchanged;
invalid lags contribute zero without lag renormalization. Across the three C
queries with all four lags interior, offset0 changes context norm by 39–62%
relative and changes L3, yet no selected weak/double outcomes change.
Five pair-weighted C weak recall .20->.20, all four hits ambiguous; confirmed
weak and both .00->.00, strong retention .2867->.2875, true-off fill 0/17,
H0 alarms 0/5, background FAR .00039794->.00039608. Full-output comparisons
include global offset0 and downstream convolutions/normalization; they cannot
isolate one query's causal effect or remove historical features.
Metadata-only strict coverage: 19 validation pairs/69 query-lags qualify; at
32s rising 4 pairs, falling 1. Current two strictly separable pairs are too few
for a stable mechanism claim. p15 8s scores assign .175 to unique same and .381
to neighbor, while 16s gives .374 vs .207; B and C weak frames both miss.
V B/C changes are observational and do not establish physical source purity.
p3 apparent C weak hits all ambiguous, with three of four lags invalid.
Independent run contains summary.json, strict_geometry_coverage.json,
selected_events_classified.png, event_logits.pt and fixed source snapshots.
Next consider metadata-only preselecting the remaining strict candidates; only
if a larger source-separable check confirms systematic Q/K misranking consider
one shared candidate scoring change, keeping V/fusion/data/loss fixed. No
automatic further forward, distribution change or training.

PAIRED RESUME 2026-11-03 — COMPLETE; no automatic further training.
Starting HEAD b2cdb1c. Original checkpoints, caches and unrelated work preserved.
Formal: runs/trajectory_feasibility_20261023/paired_resume6_20261103_formal/.
Each arm restored its own model, AdamW, StepLR, AMP and Python/NumPy/Torch/CUDA
RNG at epoch26/step36450; guarded Lightning bookkeeping normalization allowed
next-epoch resume. Actual epoch27/step37800 checkpoint also passed this check.
Fixed: podID4 A100 GPU1 PID/PGID 39694; shared: GPU2 PID/PGID 40304. Both
finished epoch32/step44550 with finite startup losses/gradients and parameter
updates; six 5400-sample epoch orders match, differ from all 27 old order hashes,
and per-epoch dataset seeds are fresh. DO_NOT_RELAUNCH either run.

A100 isolated 20+100-step end-to-end benchmark: fixed 20.63 -> 35.53 samples/s
(p50 .1912 -> .1097 s, p95 .2177 -> .1346 s); shared 18.69 -> 31.36 samples/s
(p50 .2071 -> .1239 s, p95 .2736 -> .1606 s). Data wait+H2D ~5–6 ms/step.
Vectorized original 3-bin OTA preprocessing removes per-frequency GPU sync;
no model/loss/data or input formula change. Random/zero/constant and one real
cached batch yielded exactly identical compensation; same-step loss matched,
all 11,424,600 gradients and updated parameters passed atol1e-5/rtol1e-3.
Peak formal memory fixed 3.94 GB/shared 4.14 GB. Training including validation
1383.8/1591.4 s; median train-only throughput 36.15/30.30 samples/s and
validation 78.64/82.90 s per epoch. Original anomaly detection remains off.

training_curves.csv has 66 rows, same-step sampled seg + .05 local, course vs
mixed identified; train numbers are sampled batches, not full-epoch means.
Epoch27->33 validation total fixed .023656->.023869, shared .023760->.023845;
local fell and seg rose. Threshold-.5 line F1 fixed .4446->.4413, shared
.4373->.4429; these are not FAR-calibrated test metrics or convergence proof.
Validation thresholds fixed .8085/shared .8059, target FAR .001. Frozen
source evaluation failed at unused legacy Hydra ${now:...} interpolation;
workspace resolve=False recovery ran only missing old-distribution evaluation
using the existing checkpoints/thresholds. Both evaluation/complete.json exist,
all validation/dev caches were reused; four legacy raw samples exactly matched
original input/label/mask/IDs. Recovery PIDs 42674/43057, no relaunch.

CPU cache-only paired_analysis_complete.json: comparisons fixed-before/after,
shared-before/after, and shared-vs-fixed; 120 equal-weight pairs, pair bootstrap.
Dev shared vs fixed: weak 28.65->29.48% (delta +.83 pp, CI -0.83 to +2.71),
attributable weak 3.85->3.96%, both 3.96->3.33%, confirmed both 1.88->1.46%,
strong retention 15.49->15.76%, true-off fill 3.33->4.58%, background FAR
.0007671->.0007751, H0 alarms 2->0/120. All-line coverage 30.08->30.45%
(delta +.37 pp, CI +.067 to +.662); target coverage 19.03->19.40% (delta
+.37 pp, CI +.011 to +.743). Legacy weak 25.21->24.27%, line coverage
29.89->30.09% (CI crosses zero), both 2.08% and off fill 2.5% unchanged.
No stable joint shared-score gain; no basis to extend training automatically.

One bounded FP32 validation export, existing p0/p11/p15/p20 A/B/C/D and six
batches, PID 43525, completed with cached logits exact; Q/K pre-Drift, V/lag
post-Drift and mixer-to-L3-skip hook equalities all confirmed. 16 events/156 lag
rows; five C event-intersecting cells but only two actually have weak centers.
At p11 all lag supports overlap; at p15 same-only/neighbor-only lag-weighted
mass .321/.232 and the weak event was missed. This shows candidate reach, not
proven correct identity or useful causal reading. Next single priority: a
predeclared, source-separable validation event set and one offset0 intervention,
without new training or architecture change until the user reviews the proposal.
All owned PIDs have exited. Results, fixed-rule figures, diagnostics, configs,
checkpoints and caches are under the formal run; no large artifacts entered Git.

SHARED SCORE COMPLETE 2026-11-03: original training and event-driven CPU-only
aggregation completed; both owned PIDs absent, last epoch26/step36450, 27/27
sample-order manifests equal fixed. Validation FAR thresholds fixed .7836 and
shared .7805. See SHARED_SCORE_RESULTS_20261103.md for test/legacy pair-weighted
metrics, intervals, two-peak errors, fixed p55/p0/p1 figures and ambiguity.
Test weak27.50->28.23%, attributable2.29->3.65% (CI +.10 to +3.02pp),
strict both2.08->2.29% (CI crosses zero), line coverage30.730->30.457%,
D off-fill1.67->3.33% in two changed pairs; H0 alarms2/120 unchanged. Legacy
weak24.38->23.96%, line coverage30.488->30.112%, off1.67% unchanged.
Do not promote or auto-train; retain raw-minmax fixed baseline and all results.
Main unresolved issue is weak activity vs true-off discrimination, possibly
confounded by evidence selection; causal mechanism not established. Next only
offline narrowing using retained caches; user to decide before any extra training.
DO_NOT_RELAUNCH: YES.

SHARED SCORE TRAINING LAUNCH CONTRACT 2026-10-30: one normalized shared-score
arm, seed42, 27 epochs, saved init and raw-minmax fixed reference. All four A100s
occupied by unrelated compute; hx4 GPU5 UUID f60bff70-be55-d2db-6666-3af5feafcb05
free before launch. Unique run shared_score_20261030, exact command/environment,
source manifest and expected epoch26/step36450 + val/test/legacy terminal files
recorded in launch.json. Original evaluation worker runs calibration and both
splits after training. User requests one terminal summary, no high-frequency
polling. DO_NOT_RELAUNCH: YES. Record actual PID/PGID and startup after launch.
Launched exactly once: hx4 PID/PGID3748142, /proc start ticks192597885;
initial cmdline matches launch.json. Startup32 steps: initial/loaded state hash
745a1f5c...ab4bd45 equal; loss/gradients finite, optimizer update observed,
first input/label/mask hash b375b3835f635836c6bc79ba12d74c698a891a820409449958c15fe4b9a02f21
and first sample IDs match fixed baseline, peak allocated4147656704 bytes.
Training status active at this check; terminal artifacts not yet available.
Prepared scripts/trajectory_paired_peak_errors.py for matched target/neighbor
peak errors in same both-detected frames (and strict unambiguous subset); two
CPU tests pass. Do not mistake conditional peak MAE alone for overall success.
DO_NOT_RELAUNCH: YES.

Completion plan: one background CPU-only `trajectory_completion_once.py` waits
for the owned PID using Linux pidfd (kernel event, no periodic polling), then
checks original training+evaluation terminal artifacts exactly once. Only on
successful completion, it runs the existing pair, temporal, ambiguity, peak
error and peak-shape cache analyses sequentially from a frozen source snapshot;
it never starts a model forward, training, threshold scan or another watcher.
Per-stage logs and post_analysis_status.json under the same run. Results still
require scientific review and final report; do not claim benefit before those.
Started exactly one waiter: hx4 PID/PGID3748698, pidfd attached to training
PID3748142/start192597885; post_analysis_status reports waiting. Its 279-file
post_source snapshot/manifest records ffeaf09 and executes CPU-only analyses.
No periodic polling, no new GPU forward and no automatic extra training.

SHARED SCORE PREFLIGHT 2026-10-30: candidate_score=shared_correlation is opt-in;
Q/K correlation multiplied by a single shared exp(log_scale), initial1; no
class head/bias. Existing structure/GroupNorm confidence, lags, masks, V, fusion,
raw-minmax, equalized, loss and data unchanged. Category default remains exact.
16 focused tests passed incl coordinate shifts, valid/all-invalid and Q/K/scale
gradients. On fixed cached validation batch, real full-size AMP loss .077223,
Q/K/scale unscaled gradients 4.46e-6/4.27e-6/1.67e-7 finite/nonzero; peak
3,946,103,808 bytes, zero optimizer steps. Initial state prepared under
runs/trajectory_feasibility_20261023/shared_score_20261030: 298 retained tensors
equal saved along init, only old 2 class head tensors removed, scalar0 added.
Config differs from normalized along only score setting and run/checkpoint/audit
identity. Matched fixed baseline already complete; exact data-order audit and
same val-FAR calibration. No training launched yet; before launch recheck
resources, freeze source/command/identity and create single DO_NOT_RELAUNCH job.

SHARED SCORE EVIDENCE COMPLETE: see SHARED_SCORE_EVIDENCE_20261030.md and
shared_score_probe_20261030/queries.pt, analysis.json. Four original FP32 batch
forwards reproduce caches exactly; saved complete event logits and 63 selected
Q/K/V/encoded/fused queries. All63 queries choose offset+1 and lag32; C p20
offset winner/runner logit parts bias .093, spatial mean 1.560, local −.390.
CPU head logit max difference .000462; peak indices all match. Actual correlation
not reliably discriminative; user explicitly permits fix without claiming it is.
Next implement default-off shared candidate correlation scoring with one common
positive learnable scale initialized1, preserve confidence structure, lag, value,
fusion, mask, input and loss. Mechanism tests then at most one matched training;
no extra parameter/seed sweep. No training launched. DO_NOT_RELAUNCH: YES.

SHARED CANDIDATE 2026-10-30: user replaces prior stop decision with permission
for one bounded normalized checkpoint feature export, then one primary fix and
at most one training comparison after mechanism validation. Source HEAD
7c953bee44aeebea88eaa12a18a0d923c5d813db; preserve all data/loss/thresholds.
Prior four metadata-selected validation pairs p0/p11/p15/p20 B/C/D remain
fixed. Script scripts/trajectory_shared_score_probe.py planned four original
FP32 cached batch forwards, compares logits exactly, then saves complete event
segments plus selected Q/K/V/correlation/encoded/readout/fused/delta vectors
and head weights; GT only read after forward. No extra samples or retraining.
All podID4 A100s occupied; initial fallback hx4 GPU5 is idle. Unique output
runs/trajectory_feasibility_20261023/shared_score_probe_20261030; launch.json
guards duplication; expected queries.pt and complete.json. Recheck resources
before launch. No new model changes or training so far. DO_NOT_RELAUNCH: YES.

FROZEN READOUT PROBE COMPLETE 2026-10-30: see NORMALIZED_READOUT_PROBE_20261030.md.
Fixed source86b48d4, metadata-selected p0/p11/p15/p20 B/C/D; exactly four FP32
batch encodes, logits exactly match frozen validation cache before replay. Same
V/drift/lag, original confidence and mask; offset0 only, decoder replay identity
exact, model state unchanged. All 12 selected dominant-lag readouts peak at +1;
p20 same/neighbor raw correlation softmax26.0/28.2%, learned offset18.2/67.9%.
p15 raw same/neighbor29.2/19.6%, but correlation maximum outside same support.
Selected output changes, p20-C first weak frame gains a second unambiguous
candidate with offset0; other C first frames show no weak gain and selected D
off first frames no fill. Not repeated across multiple discriminable weak events;
do not promote or replace readout, do not launch training/sweeps. Query centers
p0/p15/p20 do not themselves lie in weak frame; metadata is not forward input.
Limitation: saved actual context/fused/delta norms but not per-channel vectors or
full-frame logits; no second encoder pass to fill gap. Artifacts in
runs/trajectory_feasibility_20261023/normalized_readout_probe_20261030/.
No source model/config changes; diagnostics and task record are separate from
the user-specified fixed model source. DO_NOT_RELAUNCH: YES.

FROZEN READOUT PROBE 2026-10-30: user fixes source commit86b48d44901b5667b30b938506947760509158b2
and authorizes at most one four-pair validation encoder/offset0 replay, then
conditional single-point change and at most one training comparison. No test
selection/sweep/multi-seed. Existing metadata selection p0/p11/p15/p20 frozen
before forward; B/C/D in 4 cached batches, selection.json includes hashes and
original thresholds; cache_geometry_peaks.json includes weak peak/run diagnostics.
Current src Python equals frozen training source except added offline temporal
metrics file. Four podID4 A100s occupied by unrelated processes; fallback hx4
A40 GPU5 was idle on first inspection. Experiment uses same saved last checkpoint,
same FP32 precision; exact batch logits required before offset0, same V/drift/lag/
confidence and masks. Script scripts/trajectory_normalized_readout_probe.py,
output runs/trajectory_feasibility_20261023/normalized_readout_probe_20261030/.
No model/config/loss change; no training launched. Recheck resources immediately
before run. Single launch guard and terminal result/complete; no duplicate.
DO_NOT_RELAUNCH: YES.

NORMALIZED MOTION COMPARISON COMPLETE 2026-10-28: original process exited;
status/evaluation terminal files and last checkpoint agree epoch26/step36450,
27/27 data-order files match raw-minmax fixed. Frozen val FAR thresholds
fixed .7836, along .7847. CPU cache-only paired, ambiguity and temporal
supplements complete; all test/legacy inputs, labels and masks equal.
See MOTION_NORMALIZED_RESULTS.md for both splits, paired CIs, fixed-rule
p94/p2/p0 figures and failed examples. Test strict independent both2.083%
->1.042%, weak confirmed2.292%->2.604% (CI crosses zero), weak recall
27.500%->27.396%; every-line coverage30.730%->30.468%, longest active
miss152.22s->152.18s. D off false fill1.667% unchanged, H0 alarms2/120
unchanged. No joint benefit; do not promote along. Retain all caches/checkpoints.
Only priority: verify whether normalized correspondence responds to actual
motion direction while distinguishing neighbors; current new-model cache lacks
intermediate features, so no proven mechanism and no automatic next forward,
training, loss or parameter sweep. DO_NOT_RELAUNCH: YES.

AUTHORIZED ONE-TIME STATUS CHECK 2026-10-28 13:29 Asia/Shanghai: original hx4
PID/PGID3493155 alive, command and /proc start ticks173119831 match launch;
owned worker children present. Training log has entered epoch26 (27th/final
epoch), status still training. CPU-only last.ckpt metadata is epoch25/step35100;
26 completed epoch-order records exactly match raw-minmax fixed. No evaluation
directory, frozen threshold, metrics or evaluation complete artifact yet.
Therefore no terminal result, paired summary or joint-benefit claim is available.
No new forward, training, evaluation launch, restart, signal or config change.
Keep original process and its scheduled evaluation unchanged; next authorized
check must reconcile process/terminal artifacts, then consume original caches
with existing paired and --temporal-only readers. Do not poll continuously.
DO_NOT_RELAUNCH: YES.

MOTION CACHE DIAGNOSTICS 2026-10-28: user authorizes CPU cache analysis during
the unchanged normalized line-aware training; no polling, new forward, GPU work,
training, loss/config/model edit or frozen-source edit. See
MOTION_CACHE_DIAGNOSTICS_20261028.md. Raw-minmax fixed validation/test/legacy
temporal supplements complete: 1800 cached scenes, 450 batches, 54.9s, two CPU
threads, zero forwards. All line-hit/off counts equal original evaluator.
Test pair-equal per-line coverage30.73%, longest active miss152.22s; simultaneous
weak/neighbor2.92%, unambiguous2.08%, true-off fill1.67%. New line-aware benefit
remains unknown. Existing p15/p20 full chain reused, no replay: old residual
path is active but coordinate-specific weak benefit unproved. Learned neighbor
identity is the priority, not extending the already covering ±6Hz search.
New src/metrics/line_temporal_diagnostics.py and cache reader feed existing
trajectory_position_results.py --temporal-only; wait for original evaluation
complete before comparison. Fixed results reused; self-comparison zero delta/CI.
Do not run prepared GPU probe/real comparison scripts under the latest no-new-
forward instruction. Original evaluation caches logits, not full feature chains;
missing normalized intermediate tensors remain missing, not an implicit forward
authorization. Four focused tests pass. No processes/signals or job changes.
DO_NOT_RELAUNCH: YES. JASA attachment subsequently received and read: Xiao et al.,
Multiple DeepLofargram, JASA160:2608–2626 (2026), DOI10.1121/10.0046669.
Three mechanisms verified at pp2609–2611: coarse region detection, score-to-input
gradient recovery (Eq1), and temporal second difference on standardized then
frequency-softmax response maps (Eq6), not on frequency trajectory coordinates.
Updated MOTION_CACHE_DIAGNOSTICS_20261028.md with page references and precise
comparison. No new forwards, cache re-evaluation, training or terminal polling.

MOTION AGGREGATION SINGLE LAUNCH 2026-10-28: resolved config/source frozen at
bd9f04c, seed42, normalized line-aware initialization, matched raw-minmax fixed
baseline. Run runs/trajectory_feasibility_20261023/motion_along_rawminmax_20261028;
launch.json records exact command/environment and expected epoch26/step36450,
val threshold and both evaluation terminal files. Four podID4 A100 GPUs occupied
by compute processes; hx4 GPU5 A40 idle, selected single GPU. Expected ≈3–4h
based on prior comparison, no extra budget or automatic restart. This is the
sole missing normalized arm; do not duplicate. Launched hx4 PID/PGID3493155,
proc start ticks173119831, 2026-10-28 01:57:34 container time. Startup32 steps
passed: finite loss/gradients, parameter update, initialization hash exact,
first input/label/valid hash b375b3835f635836c6bc79ba12d74c698a891a820409449958c15fe4b9a02f21
matches raw-minmax fixed; peak allocated4145211904 bytes. GPU UUID
GPU-f60bff70-be55-d2db-6666-3af5feafcb05, compute process visible5522 MiB.
No continuous polling; wait for user instruction before terminal verification.
Training process already includes frozen-val threshold and dev/legacy evaluation.
At next instruction reconcile process and terminal artifacts, then use existing
pair aggregators, fixed p15/p20 weight plots and S5/S59 same-input real comparison.
Prepared scripts/trajectory_motion_compare_probes.py for the preselected p15/p20
validation C queries and scripts/trajectory_motion_real_compare.py for preselected
S5_180s/S59_180s real20 spectra, 40–60Hz band around existing provisional
48–50Hz raw-only reference. Both compile; neither has been run on the missing
model. Native real labels remain unknown; quantitative claims are not allowed.
Each later GPU job must freshly check A100 availability and fallback reservations.
Do not relaunch. DO_NOT_RELAUNCH: YES.

MOTION AGGREGATION 2026-10-28 STAGE2 PREPARED: one normalized line-aware arm
frozen under runs/trajectory_feasibility_20261023/motion_along_rawminmax_20261028;
no training yet. Configuration differs from finished raw-minmax fixed only in
offset list [0] -> [-3..3], saved matched along initialization and run/audit
identity; data, normalization, loss, optimizer, scheduler, AMP and27 epochs match.
297 shared initialization tensors exactly equal; line-aware11431460 vs fixed
11424600 parameters, additional correspondence head/correlation input shape.
Initial state, frozen split hashes and baseline last checkpoint verified. Use
existing frozen per-epoch order audit and val-FAR calibration. Before launch
recheck preferred GPUs, select a free single device, record command and actual
PID/PGID; never restart or relaunch an existing experiment. Existing S5/S59
real20 spectra available for later same-input qualitative comparison; no native
quantitative truth claim. DO_NOT_RELAUNCH existing runs.

MOTION AGGREGATION 2026-10-28 STAGE1: user reopens the trajectory-compatible
temporal evidence mainline, authorizes one matched comparison and per-stage
commit/push; see MOTION_AGGREGATION_20261028.md. Dual candidate remains stopped.
Fixed raw-minmax A2 uses offset0, L3 stride4x2; old along/fixed used unnormalized
raw and cannot serve as normalized paired comparison. Existing raw-minmax fixed
arm is the baseline; normalized line-aware arm is missing. Saved initializations
have297 equal shared tensors, differing corr input shape and an extra offset head;
parameter difference6860, so same scale but not strictly equal parameters.
Direct FP16 all-invalid soft-align gave NaN via 1e-8 underflow; low-precision
normalization now upcasts, FP32 behavior and actual AMP output preserved exactly;
31 focused tests pass. A2 invalid-lag weights are discarded, not renormalized;
fixed incorrect code comment only, no change to frozen boundary semantics.
Real normalized fixed model on preselected val p15/p20: confidence .9827/.9851,
lag32 .9764/.9351, cache outputs exactly identical. Only two examples; no general
gate conclusion. Four A100s occupied, used hx4 GPU5 for bounded diagnostics.
Next: commit/push this stage, then prepare exactly one normalized line-aware arm
with saved initialization, verify paths/resources/startup, follow its terminal
evaluation and compare; real clips exist but native labels incomplete. No new
training has started. DO_NOT_RELAUNCH existing runs.

DELIVERY 2026-10-28: user explicitly requested commit and push of this round's
code, paired results, failure examples and stopping conclusion. See
DUAL_CANDIDATE_RESULTS.md; p36/p2/p0 values include their ambiguity caveats.
Full predictions, figures, logs and checkpoints remain in the durable run and
outside Git. This delivery does not authorize a new training or sweep.

DUAL CANDIDATE COMPLETE 2026-10-28: read DUAL_CANDIDATE_RESULTS.md. User
requested terminal verification after pausing monitoring; recorded PID exited,
training and val/dev/legacy evaluation complete, last epoch26/step36450, all27
orders match raw-minmax. Independent pair aggregation and candidate-stage replay
used existing caches only. Dev strict unambiguous both 2.083%->1.875%, weak-frame
strong neighbor 15.833%->13.333%, all-line unmatched69.259%->71.494%; original
both2.917%->3.542%, weak27.500%->28.438%, both pair intervals cross zero. Old
weak24.375%->23.646%, D off false fill1.667%->2.500% in both splits. No joint
benefit: stop this loss increment; retain raw-minmax for subsequent formal-input
comparison as user requested; no training, sweeps or automatic follow-up. Failed
examples p2 etc and full figures/results under dual_candidate_20261027/results/.
No job or watcher remains. DO_NOT_RELAUNCH: YES.

USER PAUSED MONITORING 2026-10-27: user requests no ongoing polling and no
verification until their subsequent instruction. Stopped only owned watcher
process group3423169, without signaling training PID/PGID3418295. Last observed
18/27 completed; do not treat recorded PID as proof of later liveness. The
training worker's already-scheduled validation calibration and dev/legacy
evaluation remain in its process chain; do not duplicate, stop, or relaunch.
After user instructs, reconcile process identity and terminal artifacts first;
if evaluation completed, run existing frozen pair aggregator and hashed
supplementary_all_truths_far.py once, inspect results and decide. No background
watcher remains. DO_NOT_RELAUNCH: YES.

DUAL CANDIDATE PREFLIGHT 2026-10-27: new user authorizes at most one treatment
training, with raw-minmax as baseline; no old training replay. Frozen raw-minmax
validation threshold .7836, 120 C pairs/272 weak frames: local double-peak shapes
81 frames, both above threshold 19, all19 in distinct threshold runs; global
two-line matches14, of which 5 have a cross-tolerance ambiguous assignment.
The chain stages are not necessarily nested because local 1Hz and global 2Hz
match different truths. See runs/trajectory_feasibility_20261023/
dual_candidate_preflight_20261027/result.json. Among129 locally separable frames,
64 double shapes,14 both above,10 global double (1 cross-tolerance ambiguous).
Additional check: none of the272 validation weak frames had another unknown or
boundary track centered within either local ±1Hz window, so the129-frame group
is unchanged by that check; this is not a physical separability claim.
Fixed first cache-order failure plots saved under dual_candidate_preflight_20261027:
no_two_peaks.png (val p0 frame17) and two_peaks_subthreshold.png (val p2 frame65).
Top plot is pre-adapter raw input, bottom is normalized-model probability, and
the threshold is its already-frozen validation threshold .7836.
64 cached-logit loss probes all yield one nonzero gradient bin, no valley
constraint; not evidence of whole-segment suppression or guaranteed separation.
Actual model AMP backward on cached val p2 frame65: auxiliary loss .760456,
296 finite nonzero parameter gradients, seg head gradient norm .968683, peak
allocated 994634240 bytes, zero optimizer steps, hx4 GPU5 (all four A100 busy).
First16 C train scenes at epoch0 rendered on CPU: 42 weak frames, 24 eligible
under local windows in 10 scenes; bounded sample only. Thus confidence/peak
formation is the selected blocker, not candidate extractor; results do not yet
establish a candidate benefit. Implemented default-off dual loss; disabled loss/
logs/gradients exact, H0/empty and overlapping masks tested (21 tests pass).
Four validation C samples under AMP gave finite298 parameter gradients, four
eligible frames, peak3748711936 bytes, no optimizer step. Frozen train manifest
has1080 unique C pair IDs per epoch in all27 epochs. Loss averages eligible
frames within each pair then eligible pairs within each minibatch; stochastic
updates are not an exact epoch-wide pair mean. First64 train C samples give
25/152 eligible weak frames in12 samples using the stricter actual helper;
earlier24/42 in10 of16 was a broader geometry-only count, not training coverage.
Prepared runs/trajectory_feasibility_20261023/dual_candidate_20261027 with
frozen source, initial identity, raw-minmax baseline and exact epoch-order audit.
Both-split unambiguous-outcome aggregator self-comparison produced zero deltas.
One treatment launched hx4 GPU5: all four A100 occupied; A40 GPU5 idle.
Command/environment/expected artifacts were recorded before launch in launch.json;
PID/PGID3418295, /proc start ticks167043362, 2026-10-27 09:04:49 container time.
Expected last epoch26/step36450, validation threshold, dev/legacy evaluation and
pair results. DO_NOT_RELAUNCH: YES. Next verify startup finite gradients/input hash,
then follow this same process through terminal state, evaluation and pair analysis.
Startup32 steps: finite loss/gradients and update, initial state identical,
first raw-input/label/valid hash b375b3835f635836c6bc79ba12d74c698a891a820409449958c15fe4b9a02f21
equals raw-minmax baseline, peak allocated3943056896 bytes. Epoch0 order matches.
Owned watcher PID3418405 replaced by PID3419377 (only owned watcher stopped) to
also run independently hashed supplementary_all_truths.py: target/neighbor
candidate is ambiguous when within2Hz of ANY other active truth, including B
other lines; frozen original comparison remains unchanged. Both-split self-test
for all-truth version gives zero deltas. Watcher starts CPU aggregators only after
evaluation/complete.json, never starts/restarts training. Source used by training
remains unchanged; supplemental file/hash are separate in run directory.
Watcher3419377 replaced by owned watcher3423169 to use independently hashed
supplementary_all_truths_far.py: also compute pair-weighted FAR/H0 and paired
intervals. Both-split self-check reproduced zero deltas and prior pixel FP,
negative denominators and H0 counts exactly. No training process was signaled.

DELIVERY 2026-10-27: user requested documenting and committing/pushing raw
minmax negative result, B/C analysis and proposed dual candidate hypothesis.
See RAW_MINMAX_RESULTS.md, BC_CANDIDATE_RESULTS.md and DUAL_CANDIDATE_PROPOSAL.md.
Proposal only; no further training or new model forward authorized by this request.
Retain matched-fixed; do not relaunch completed training. Large caches, logs and
checkpoints remain only in durable runs. DO_NOT_RELAUNCH: YES.

B/C VALIDATION CACHE ANALYSIS COMPLETE 2026-10-27: read BC_CANDIDATE_RESULTS.md.
No model forward/training. All120 B/C pairs pass available metadata/track/valid
checks, and 240 scene weak counts match original evaluator. Of272 weak frames,
143 ambiguous by local geometry, 129 frames/60 pairs locally separable. Global
B0->C1 occurs123 frames, 118 assigned C target candidates also within2Hz of
neighbor, not evidence of independent target detection. In separable subset,
pair-mean two local peak shapes49.167%, both above threshold6.250%, both finally
matched5.000%; no two shape50.833%, two shape but subthreshold42.917%. Both
failure categories material; preserve matched-fixed and do not train or sweep.
Next decision needs a falsifiable single hypothesis for independent candidate
separation/confidence, without claiming identifiable physical source or causality.

RAW MINMAX COMPLETE 2026-10-27: single hx4 GPU5 run exited successfully;
last epoch26/step36450, training 11795.25s, evaluation and paired aggregation
complete, watcher exited. All 27 actual epoch order files equal matched-fixed;
first batch input/label/valid and saved initialization matched. Original loss,
architecture, optimizer, schedule, AMP and budget retained, Lpos/line-balance off.
Validation FAR<=0.001 thresholds fixed 0.7927 baseline, 0.7836 treatment.
Each dev and old regression 600 samples/120 pairs, exact cached raw input/labels/
valid checked. Dev pair-mean weak recall 26.250% -> 27.500%, paired 95% interval
delta [-1.458,+3.958] percentage points; B 10.000% -> 9.167%, C 42.500% ->
45.833%; common weak MAE 0.954394 -> 0.985939 Hz (49 common pairs), C neighbor
15.433% -> 15.420%, C both 3.333% -> 2.917%, D false fill 3.333% -> 1.667%,
H0 scenes 3/120 -> 2/120, background FAR .000779219 -> .000784242. Legacy weak
23.438% -> 24.375%, common MAE .958291 unchanged (51 common pairs), C neighbor
15.723% -> 15.599%, C both .833% -> 1.250%, D false fill 1.667% unchanged,
H0 2/120 unchanged, background FAR .000752959 -> .000772188. Different common
sets from Lpos comparison explain different baseline conditional MAEs. No joint
benefit: retain matched-fixed, stop normalization increment; no further sweep or
training. Figures fixed maximum gain/loss/first unchanged p2/p55/p0; reused plot
labels treatment as 'position', which means raw minmax here, not Lpos. Results and
figures under runs/trajectory_feasibility_20261023/raw_minmax_20261027/results/.
DO_NOT_RELAUNCH: YES. Next scientific direction: weak-line independent detection
and dual-line fidelity near strong neighbors; no automatic follow-up run.

RAW MINMAX 2026-10-27: user authorizes one controlled 27-epoch run and terminal
evaluation. Baseline fixed initial file, last checkpoint and 27 epoch orders exist;
prepared independent runs/trajectory_feasibility_20261023/raw_minmax_20261027.
Adapter-only raw frequency min-max FP32 epsilon 1e-8; equalized from original input.
Initial tensor identity and 11,424,600 parameters checked. Adapter unit test and
cached actual sample AMP forward/backward finite passed; two channels and equalized
unchanged. All four podID4 A100s occupied; hx4 A40 GPU5 observed idle and selected.
Launched once hx4 PID/PGID 3390868, proc start ticks 165079276, GPU5,
2026-10-27 03:37:28 container time; command and environment in launch.json.
Startup 32 steps passed: finite loss/gradients and update, initial identity exact,
first batch input/label/valid hash b375b3835f635836c6bc79ba12d74c698a891a820409449958c15fe4b9a02f21
matches prior epoch0 archive, peak allocated 3,943,038,464 bytes. Next: monitor through last checkpoint and val-frozen
evaluation, then paired results and predeclared figures. DO_NOT_RELAUNCH: YES.
Owned completion watcher PID 3391439 waits for training/evaluation process exit;
only if evaluation/complete.json exists it runs the existing pair aggregator into
results/ and analysis.log. It does not restart training or evaluation.

LPOS DELIVERY2026-10-27: user explicitly authorized code/negative-result/task-record
commit and push to exp including necessary analysis caches. Bounded exception at
evidence/lpos-controlled-20261027/; read its README/manifest and verifier results.
Contains pair summaries/configs/thresholds/27epoch orders, calibration histograms,
and9already-selected B/C/D event/context windows(p26,p118,p0), original precision,
full frequency with metadata/masks and3figures. No checkpoint/full prediction or
feature batch enters Git; full durable artifacts retained. No model forwards or
training for delivery. Existing negative conclusion/stop rule unchanged; retain
matched-fixed. Resource guide updates from prior explicit user request included.
Archive1,337,933bytes/2parts/92files; all hashes and empty-directory restore pass,
18selected weak-outcome replays and complete masks exact, validation thresholds
and pair-bootstrap interval reproduced. Verification in evidence directory.
Commit identity is in Git; delivery receipts stay in ignored run/delivery_20261027/.
This authorization supersedes historical no-commit/push notes below, not the
scientific stop. DO_NOT_RELAUNCH: YES. No new experiment or pending analysis.

LPOS COMPARISON COMPLETE2026-10-27. Read POSITION_SUPERVISION_RESULTS.md.
One new seed42 run completed last epoch26/step36450, all27epoch orders exactly
match matched-fixed; full optimizer/scheduler/scaler/RNG saved, no restart.
Only original_total+0.005Lpos, line_balanced disabled, original local BCE retained.
Frozen val threshold0.7927/0.7914, histograms independently reproduced; unchanged
2Hz one-to-one. Dev pair-mean weak26.250%->26.458%(delta+0.208pp,95%pair interval
[-0.208,+0.729]pp); B10%both,C42.500%->42.917%. Common weak MAE0.954496Hzboth,
common width1.058824->1.068627bins, all-line unmatched69.119%->69.308%.
Cneighbor15.433%->15.404%,weak-neighbor15%both,dual3.333%both,D3.333%both,
H0scene3/120both,actual dev FAR0.000779219->0.000780396.
Full weak-mask coverage B223/272,C59/272; covered recall8.5%both, coveredcommon
MAE0.945042Hzboth; increase in skipped group only. Both groups remain overall.
Old regression weak23.438%->24.167%,C42.708%->41.875%,D1.667%->2.292%,common
MAEunchanged,H0scenes2/120both,FAR0.000752959->0.000740532. No joint benefit.
Training14846.24s/4.124h, median within-epochstep0.26628->0.29789s(+11.87%,
includes data waits, different sessions), same11,424,600params/~3.94GBstartuppeak.
Initial automatic regression failed only due frozen-source artifact root; old
status/log preserved under evaluation_repair_20261027. Missing legacy600forward
completed on idle hx4GPU5 after all4A100s confirmed busy; originalval/test caches,
metrics andthreshold untouched. No training relaunch. All processes exited.
Results/cache/3fixed-rule B/C/D figures p26,p118,p0 saved under the run; source and
checkpoints preserved. Correctness34pass/1GPUskip+9wiring/bootstrap+2path tests.
STOP THIS INCREMENT; retain matched-fixed, record negative screening evidence.
No second training/weight/module/seed or stopped diagnostic restart. No pending
job or further experiment. No commit/push. DO_NOT_RELAUNCH: YES.
Earlier entries below are historical execution records, superseded by this outcome.

LPOS CONTROLLED TRAINING AUTHORIZED2026-10-26. User explicitly supersedes the
earlier no-training admission decision for this single comparison. Read
POSITION_SUPERVISION_PROTOCOL.md. Original matched-fixed reused, not restarted.
Only original_total+0.005*Lpos; original local BCE and all other losses retained,
line_balanced disabled. Native +/-1Hz masks shared with offline covered/skipped
strata. Same saved exact initialization, seed42, batch4,5400samples/epoch,27epochs,
last epoch26/step36450; same data order checked against baseline each epoch.
34focused tests pass,1existing GPU skip; frozen old loss/logs/gradients exact.
Selected hx4 GPU5 free; GPU4 and other tasks occupied/protected. Run root:
runs/trajectory_feasibility_20261023/position_supervision_20261026/.
Frozen source/config/protocol prepared. Launched hx4 PID/PGID3297070,
start_unix1793001810, MASTER_PORT45615; identity is in launch.json/status.json.
Command workplace Python source/scripts/trajectory_position_experiment.py
run <run_root>. Expected terminal last.ckpt(epoch26/36450), evaluation/threshold.json,
validation.json,metrics.json,legacy_metrics.json,complete.json. Follow this one job
through terminal state and evaluation; do not stop at startup. No old exploration
restart, new input diagnostic, weights/seeds/modules/sweeps or second training.
DO_NOT_RELAUNCH: YES. Continue results analysis only after terminal artifacts.
Startup verified at32steps: finite loss/gradients, parameter update, exact saved
initialization and exact first-batch input/label/valid hash versus original fixed
epoch0 archive. Median post-warmup batch about0.27s; peak3,943,070,720bytes.
New offline aggregator selfcheck reproduces old0.2625 weak recall and all zero
self-deltas. Full weak-frame masks on old dev-test B223/272(81.99%),C59/272(21.69%);
both strata remain in overall denominators. Additional wiring/bootstrap9tests
passed. No change to frozen training source after launch. PID3297070 active.
USER STOPPED CONTINUOUS MONITORING2026-10-26. Stopped only monitor PID3297886;
training PID3297070 confirmed alive, not signaled/migrated/restarted. Last monitoring
record: epoch1,step1519,one completed epoch, whose order matches baseline. Await
user notification before further manual experiment/result analysis. The existing
training worker's already-scheduled automatic evaluation remains part of that
one process; check its actual terminal artifacts before any later evaluation to
avoid duplicate work. No monitoring job remains. New resource preference in
AGENTS.md is podID4 A100 first for future launches; this active job stays onhx4.

LINE-BALANCED LOCAL SUPERVISION COMPLETE2026-10-26. Read LOCAL_LINE_SUPERVISION.md.
Default-off option in existing BiEGPGLGLoss replaces positive local BCE organization
with equal-per-line contributions at original total positive mass; background and
seg loss retained, ambiguous positives fall back to old pixel term. Independent
+/-1Hz windows localize seg sigmoid-mass centroid, coefficient0.1 within local0.05;
skip physical support overlaps, off/unknown/boundary/invalid/nonrepresentable windows.
Native local/seg256x256,1Hz; coarse/interpolated local refused. Train/val metadata
shared-crop wired, never in inference. No architecture/data/threshold change.
All600fixed validation caches reused:120Cpair/272weak frames; pair-local input/output
topology observed +/-1Hz separately from original global2Hz matching. Inputtwo63;
38output missing/shifted,20belowthreshold,2globalassignmentconflicts,3retained.
Local above-threshold dual peaks12->final local12, original globaldual7; postprocess
loss0, no NMS. Cweak hits exactly match prior frozen evaluator in all120pairs.
Initial global-matching/shape conflation corrected, old attempt preserved; no new
model forwards. Clean components absent, cannot claim physical inseparability or
prove all observed peaks are target-specific. Cline activity lengths equal in
120/120pairs, so strong-line annotation-weight dominance not established.
Coverage on600cached labels:836100/1073664=77.87% positional,237564overlap skips;
92.31%positivepixels attributed, remainder old BCE. 50CPU tests passed,1GPU skip,
including old behavior, line weights, off/H0, crop/task wiring, mixed precision
and diagnostic counterexamples. Compile/diff passed. Artifacts line_balance_20261026/.
Training admission NOT established: no actual launch plan/command or job, no baseline
retrain or short continuation. Fixed initialstate still available; any future
authorized single treatment must match seed42/data/27epochs (or paired same-ckpt,
same-step continuation), never extra budget for treatment. Historical test remains
development evidence. No further probes/modules/sweeps; centered/fivepoint/queryswap
remain stopped. User authorized this round's commit/push to exp; delivery includes
code, tests and this evidence report. Runtime caches remain in the ignored run
directory; no edits to other research tasks/results. Commit identity is in Git.
DO_NOT_RELAUNCH: YES. Earlier records below are historical completed work.

DELIVERY2026-10-26: user explicitly authorized commit/push with necessary caches.
Read DELIVERY.md and evidence/trajectory-feasibility-20261026/README.md. Preserved
remote4cea55f historical results/journal and integrated both implement.md records;
original /data/home checkout untouched. Bounded evidence archive35,987,747bytes,
200files/35parts,214original-position vector records, no complete checkpoints/
feature batches or raw recordings. Independent float64 score error1.79e-7,
all hashes and empty-directory restore verified. 48focused CPU tests passed,
changed Python compile/diff checks passed. Existing stopped scientific scope
unchanged. No new training/experimental samples/model forwards; sampling only
exports already-used cache positions. GitHub connector transfer replaces failed
SSH; delivery identity/status is in Git and ignored delivery_20261026 receipts.
This user authorization supersedes historical no-commit/push statements below;
it does not authorize any further experiment. DO_NOT_RELAUNCH: YES.

FIXED-A-SOURCE QUERY SWAP COMPLETE2026-10-26. Read QUERY_SWAP_RESULTS.md.
No pending/automatic jobs or follow-on experiments. DO_NOT_RELAUNCH: YES.
hx4 workplace Python CPU2threads, CUDA invisible; zero model/checkpoint/
optimizer construction, training, modules, sample or threshold changes.
31original A configurations(19raw+12p20L1/L2/L3); exact old fivepoint sampler,
coordinates, source validity and all4lags. A sources identical in A/D modes.
All31same-fixed signs unchanged, and same-mirrored signs unchanged. Target
presence changes margins but not these wins/losses. p20rawlag32 m_A=-0.169446,
m_D=-0.190713,delta=+0.021267: target helps but wrong ranking persists. p15
rawlag16 m_A=+0.041115,m_D=+0.041759,delta=-0.000644: success persists without
query target. p20L3lag32 +0.008768/+0.007054,delta+0.001714 also stays positive.
Thus fivepoint rank success lacks established query-target specificity. Do not
call target effect zero, pure noise causation, fundamental input ambiguity or
unique encoding/sampling loss. Neural D queries include receptive-field/GN
context; A sources still contain target. Stop using this criterion to locate
encoding loss; no stage3 replay or descriptor/window/loss/readout trials.
Artifacts query_swap_20261026/: protocol/source.py,result,31query/20lag/5pairlevel
CSV,paired raw plot,verification. A reproduction error0,delta algebra1.15e-7,
4zero-displacement rows exactly0,input/source hashes unchanged. Existing4sampler
tests reused; syntax/diff checks passed. New offline script SHA
e45745adb32fc33362d2e08f41fad422d2bee4209ecef3fa33c49ca5f0fc9ec7.
No commit/push. Prior proposed steps below are completed historical records.

A CONTROL REVIEW COMPLETE2026-10-26. Read A_CONTROL_REVIEW.md before any next step.
Only old cached scores/descriptor geometry analyzed; no new model forwards,
training, modules, samples, threshold or production-code changes. Small/zero
displacements explain weak dynamic contrast in several lags, but not all:
p20lag32 raw same/fixed source cosine0.65109, query scores0.65426/0.82371,
mirrored0.97557. p20lag16 exactduplicate. Normal A is not clean high-SNR control:
rawquery||A-D||/||A||~2.0-4.7%. Five-point identity readability unvalidated;
cannot conclude input fundamentally unidentifiable or isolate encoding/sampling.
Split old strongest-control metric from same-fixed: p15A equal-lag same-fixed
+0.003104 but only1/4positive vs strongest-0.016748; no change to old stability.
Artifacts a_control_audit_20261026/{protocol,result,lag_table}. Reproduced A
scores exactly(error0); all4input hashes unchanged. No pending/automatic jobs.
Next proposed, NOT EXECUTED: one CPU cached A-query vs D-query counterfactual,
fixed A source vectors/old coordinates/masks/all4lags;19raw A configurations
plus12p20 neuralfeature configurations, no p15A forward. Compare same-fixed
m_A,m_D,m_A-m_D to test query-target specificity; geometry duplicate retained
as boundary. This is a plan, not a new approved training/readout candidate.
Do not run stage3, change descriptors or revive centered-offset correction.
DO_NOT_RELAUNCH: YES. Previous records below are completed historical context.

INPUT->L3 CACHED AUDIT COMPLETE2026-10-24. Read INPUT_L3_RESULTS.md.
No pending jobs/actions. DO_NOT_RELAUNCH: YES. Frozen p15/p20 B/C/D and available
A only; no sample expansion, training, new encoder/decoder/stage3 forwards,
model/loss/data/threshold changes. Grid anchors input/L1(t,f),L2(2t,f),L3(4t,2f);
historical4t+2 supervision unchanged. 4focused CPU tests passed. Successful
analysis SHA60518bdeb19d6a838ff17f119045ad508492e2206dd21c0408de092fb76b0ca8.
BDcore concentration input/L1/L2/L3 p15 99.94/92.71/78.20/31.14%, p20
99.89/80.38/12.93/3.55%; BD remains nonzero atL3. These are response localization
fractions, not retained information/detection rates. p20 diffusion already atL2.
All27path summaries fail frozen stable criterion, including available Acontrols;
p15 neural A missing. p20L3 positive mean A/B only1/4positive lags. Input
unidentifiability is NOT established; L2retained->L3loss NOT established;
encoding vs sampling root cause unresolved. All4partial-replay triggers false:
DO NOT run conditional stage3 or invent follow-on probes. Actual weak-frame
p20lag32=-1.7232Hz,lag16=0; all selected displacements below2HzL3 grid width,
descriptor windows overlap. Scale constraint is not causal sampling-loss proof.
Artifacts input_l3_audit/: protocol,source/source_attempt02,attempt01 serialization
failure record,successful result/analysis_cache,core/response/path/coordinate CSV,
4paired PNGs andverification. 6input hashes unchanged,350file initial snapshot
intact;2legacy non-imported tool snapshots differ from currenttree, disclosed in
report; production model/loss/config match snapshot. No commits/push.
Previous planning/authorization paragraphs below are historical completed records.


2026-10-24 USER STOPPED CENTERED-OFFSET CANDIDATE. No further centered readout,
lag/fusion repair or training. Planning-only input/L3 review complete; read
INPUT_L3_FALSIFICATION_PLAN.md. No new model/encoder/decoder forward this turn.
CPU inventory confirms cached L1[32,256,256],L2[64,128,256],preDriftL3[128,64,128]
for p15/p20 B/C/D. p20Afeatures cached; p15Ainput only, features missing.
Raw input is retained alongside equalized channel. Shared4t+2 target convention
is not local strided-convolution grid anchor4t; do not change supervision.
p20lag32 at semantic74=-1.5549Hz vs anchor72=-1.1657Hz, both negative. Sampling
coordinate interpretation must be checked before info-loss attribution.
Proposed next only: cached paired B-D/A-D response localization + fixed physical
patch/path ranking (same/fixed/neighbor/mirrored) across input/L1/L2/L3, using raw
weak query frames and all4lags, no best-lag/threshold/window sweep. Positive
control failure/inconsistent evidence means inconclusive, not fundamentally
unidentifiable. If L2 retains distinction and L3 loses it, conditional partial
L2->L3 stage replay <=2original batches, dense preNorm linear stride-phase check;
no full encoder/decoder/new sample. Neither scoring nor partial replay executed.
Inventory artifact input_l3_plan/cache_inventory.json; plan has explicit exits
and no automatic jobs. Existing source/thresholds/checkpoints unchanged.


OFFSET-CENTERED CACHED REPLAY COMPLETE2026-10-24. Read CENTERED_OFFSET_RESULTS.md.
PID/PGID3023356 exited successfully. Only frozen p15/p20 B/C/D, original batches
0019/0025; zero encoder/Drift/lag/value projection calls, no training/data/
model/loss/threshold change. Cached lag/confidence/value/Drift and alpha/skips
preserved. Normal mixer/decoder outputs exactly equal previous cache; model
parameter/buffer digest unchanged, no gradients. 4mixer/decoder batch calls only
(2identity+2candidate), source SHA740accf3645719ebae969957ce27dbec11c16961149e6b645026aeec42e0b910.
Weights flatten nearln7: p15entropy1.0695->1.9412,p20 1.3975->1.9297.
Weak hits unchanged p15B/C0/4 each,p20B0/1,C1/1; p20same202Hz peak,error1.37569Hz,
weak matchedwidth1bin, weak neighbor still0/1. Cfull neighbor retention p15
98->96/256,p20 212->209/256; Dfalsefill0/5 both; backgroundFP313->322/379653.
Conclusion: removes default preference but no net detection benefit; stop this
candidate, no retraining or follow-on lag/fusion/module trials. Conditional2pair
probe only, no population or matched-FAR claim. All artifacts in
mechanism_validation_20261024/centered_offset_replay/: protocol/source/launch,
replay_complete,2replaypt,metrics.json/core_table.csv,2pairedplots,verification.
1focused CPU test passed; formula tests reused. No commits/push. No jobs pending.
Prior authorization/planning paragraphs below are historical completed records.


2026-10-24 authorized offset-only centered cached replay is starting. No encoder,
training, data, modules or threshold change. Reuse frozen p15/p20 B/C/D and
original batch4 caches0019/0025. Candidate removes only offset spatial-mean
projection, retains explicitbias; original cached lag/confidence/value/Drift,
alpha and decoder skips preserved. 1CPU test passed. GPU4 idle checked; hx4
workplace Python, frozen centered_offset_replay/source. Prelaunch protocol.json
records code/feature cache/selection hashes, command and budget4mixer-decoder
batch calls (identity+candidate for2batches); zero encoder calls. Expected
replay_complete.json then metrics.json/CSV and2paired plots. Actual PID in
launch.json after start. DO_NOT_RELAUNCH: YES; reuse successful replay caches.
Next collect job, summarize weak/localization/neighbor/width/D and decide whether
candidate only flattens weights or yields net detection gain. No follow-on trial.


P15/P20 SELECTION ROOT-CAUSE AUDIT COMPLETE2026-10-24. Read SELECTION_ROOT_CAUSE.md.
CPU cached-head replay only; no new encoder/decoder, training, modules, threshold.
Raw lag32 same/neighbor mass p20~25/25.6%, not clear correspondence. Structured
head amplifies default+1: explicit bias only16.3%, mean-feature+bias70.5%; actual
p20+1~57.4%. Offset-flat correlations still+1~62.7%. Mean encoded p15/p20 cosine
0.99999976. All6832valid sites in each6selected B/C/D maps argmaxoffset+1 and
lag32; local selected-case evidence only. Lag explicitbias32~28.6%, mean-feature
98.8%, actual98.1%. p20 local deviations oppose+1/lag32 but common mean dominates.
Only candidate proposed: center encoded spatial mean for existing offset head,
retain bias and all lag/confidence/value/fusion/loss. Cached logit-only check
reduces p20 neighbor69.5->23.7%, but nearly uniform, argmax0 (not negative tracking),
and reduces p15 same mass72.8->31.5%. No detection gain established; production
model NOT changed, no retraining justified. Optional next bounded validation
would be this ONE candidate's cached mixer/decoder replay on same p15/p20,
not executed or queued. Do not auto-retrain or change lag simultaneously.
Artifacts selection_root_cause/result.json84queries/6maps, core_table.csv,
head_diagnostics.png, centered_candidate.json, attempts/source/verification.
2tests passed; CPU-vs-GPU max prob difference0.000202, all queried argmax stable;
no threshold rescoring. Model parameters/buffers unchanged. No further jobs.


2026-10-24 user authorized p20 versus p15 selection root-cause audit only.
Use frozen p15/p20 B/C/D cached feature batches; no encoder/decoder or training.
CPU workplace Python; exact structure/offset and lag head replay first, then
bias + spatial-mean + local-deviation affine margin decomposition, candidate-
flat/zero/reflected correlation sensitivity checks. Output selection_root_cause/
result.json + core_rows.json + plot, source snapshots recorded before execution.
No threshold, data, model edit or other sample selection. Need decide minimal
single-interface repair only if evidence supports it; raw correlation quality
must be assessed before treating raw softmax as an improvement. No automatic
retraining or cached-encoder export relaunch.


VALIDATION MECHANISM CHECK COMPLETE2026-10-24. Read VALIDATION_MECHANISM_RESULTS.md.
Selection fixed before inference: p15/p20/p11/p0 validation B/C/D only.
Only4full original batch4 forwards,16inputs; PID/PGID3021128 exited successfully.
Normal cache and identity replay exact; model parameter/buffer digest unchanged;
offset0 preserved Drift/lag logits. Fixed-model predictions reused, no newdata/
training/optimizer/modules/threshold changes or newtest samples.
At p20 dominant lag32 weight98.10%, same support11.57% vs neighbor69.50%,
argmaxoffset+1 against negative true displacement-1.555Hz; adjacent cells agree.
This establishes a local evidence-selection failure. p11 shared support73.08%
remains ambiguous. p15 same support72.79% but source evidence usability unresolved.
Residual0 removes p20 C202Hz hit (original/offset0 both hit with1.37569Hzerror,
no neighbor retained); branch active, coordinate-specific detection gain absent.
Confidence~0.96-0.98 and relative residual~0.11-0.33; no closed-gate/total bypass.
Value source sensitivity present but no component-purity/decode-only attribution.
All Bweak recalls0, all Dfalsefill0 in these4pairs/modes; conditional probe only.
Artifacts mechanism_validation_20261024/: selection/protocol/launch/export_complete,
4batch feature caches, mechanism_table.csv/json, evidence.json and48-row CSV,
156adjacent queries, source_profiles.json and8paired/source-profile PNG figures.
2focused tests passed, source and cache identities checked; no commits/push.
No further jobs or sample expansion pending. DO_NOT_RELAUNCH: YES.
Prior authorization/planning records below are completed historical records.


2026-10-24 user authorized bounded validation mechanism check. Selection frozen
from cached metadata only: p15 separate/center, p20 separate/offcenter, p11
support-overlap, p0static. Only4original batches (0000,0014,0019,0025)/16inputs.
No training/new data/threshold changes. mechanism_validation_20261024/protocol.json
pins source/selection/thresholds and command. 2CPU replay/phase tests passed.
GPU4 checked idle; hx4 workplace Python, UID20240803, batch4 FP32. Export once
with read-only hooks; identity replay must match exactly; offset0/residual0
use shared encoded features. DO_NOT_RELAUNCH: YES. Expected export_complete.json
and4batch caches; next summarize cached features into event evidence and plots.
Actual process identity in launch.json after launch; do not start a second export.


2026-10-24 follow-up mechanism review complete: read READOUT_MECHANISM.md.
No new forwards/training/data/threshold changes. CPU-expanded cached test
p7/p26/p48 and read final alpha values; evidence under evaluation_20261024/
failure_mechanism_details.json. p48 fixed weak hit is nearer its neighbor;
p26 gain is C threshold crossing with missing neighbor; p7 detects only neighbor.
All three weak events miss the defined coarse centers. Pre-Drift q/k versus
post-Drift values and residual T(fused)-fused are verified code interfaces,
not proven causes. No attribution to correct correspondence yet. Proposed
next bounded check: validation geometry-only selection <=4pairs, then <=12
original batches of read-only along-model hooks plus cached decoder replay
(identity/offset0/residual0); fixed predictions reused. Plan NOT executed.

2026-10-24: TRAINING AND FROZEN EVALUATION COMPLETE. DO_NOT_RELAUNCH: YES.
Read READOUT_RESULTS.md for the final core comparison and stopping decision.
Both last checkpoints verified epoch26/global_step36450; original training
PIDs exited. Evaluation complete for600val+600compact test+600legacy test per
model. Thresholds val-only along0.7905/fixed0.7927, unchanged on either test.
120pair equal-weight weak recall26.354% vs26.250%; B10% vs10%, C42.708% vs42.500%.
Dynamic[1,2)Hz15pairs13.333% vs10%, but B0% in both; >=2Hz1pair identical.
Common matched weak localization0.94519 vs0.94009Hz; Cneighbor retention15.342%
vs15.433%, weak-frame both-hit3.125% vs3.333%; Dpair mean3.333% both.
Test actual background FAR0.000774693/0.000779219; H0scene3/120 both.
Old-distribution regression weak recall23.333%/23.438%, reported separately.
No net dynamic readout advantage established; stop current combination expansion.
No more training, seeds, modules, sweeps or additional test selection pending.
Do not infer a unique scale/decoder failure or correct model correspondence.
Artifacts readout_training/evaluation_20261024: core_results.json/core_table.csv,
per-arm threshold/validation/metrics/legacy_metrics, val verification, legacy
summary, frozen identities/sources and3paired figures under figures_final/.
3focused tests passed; per-scene weak counts match shared evaluator, manifest
IDs and paired input/GT/valid checked. Summary/figures reuse cached predictions.
No commit/push. Historical startup/repair operations below are completed records.

### Completed repair operational record (historical)

User now requests "修复这个问题" after the proposed matched anomaly-off/checkpoint
recovery. This authorizes the necessary scoped pause/stop and continuation of
these TWO jobs; no unrelated jobs, fresh training or scientific changes.
Recovery in progress under <cohort>/runtime_repair/. First preserve each complete
epoch0 checkpoint (1350steps,5400samples), then pause ONLY its verified owned
PGID, preserving logs/source. A one-shot CPU controller waits at most90min,
checks full optimizer/scheduler/scaler checkpoint and epoch-order artifact,
and sends SIGSTOP only to PIDs/PGIDs2917390 and2917391 after identity checks.
Command: hx4 UID20240803 /workplace/conda/bin/python
<cohort>/runtime_repair/pause_at_checkpoint.py; CUDA_VISIBLE_DEVICES empty,
CPU threads1, log runtime_repair/pause_controller.log. Expected terminal
artifacts: per-arm pause.json/resume.ckpt and pause_complete.json. No training
launched by this controller. DO_NOT_RELAUNCH: YES. Actual controller identity
will be recorded in pause_controller.json. Prepare/test explicit matched
resume semantics and anomaly=false before terminating the paused groups.
Old snapshots remain immutable; continuation gets a separate frozen source,
resolved configs, provenance, status/log files and startup throughput check.

Recovery preflight passed:5 focused tests including real Lightning uninterrupted
vs resumed state/order equality; full-size CPU A2 along/fixed forward/backward
consume no global RNG or mutate parameters/buffers; two v4 samples are invariant
to global RNG. Epoch0 DistributedSampler/descriptor order exactly matches the
saved5400-sample hash. Legacy RNG absence is an explicit verified exception;
future checkpoints persist RNG. No formal optimizer step in these CPU probes.
Frozen recovery source SHA2569cbb708d2592f8c092b0a2250e326d79553173fffdb18a5eb74e9d49714f6976,
346files, four scoped changes (trainer config, existing runner/audit, test).
CPU pause controller PID/PGID2926677 is waiting for along's first checkpoint;
fixed old group2917391 is paused with full checkpoint epoch0/step1350. Its
latest logged step before pause1399 means an unsaved tail is rolled back;
do not claim zero discarded computation. Resume snapshot SHA256
67431bd9c1feaf23af2488429bc64f116c8ab8fd6e9a378660ba79901051248f.
Planned continuation command per arm: /workplace/conda/bin/python
<cohort>/runtime_repair/source/scripts/trajectory_readout_train.py
--resume-attempt <cohort>/runtime_repair/<arm>, cwd recovery/source, GPU4/5,
hx4 UID20240803, seed42, remaining26epochs (total27,36450optimizer steps).
Only detect_anomaly is disabled; explicit checkpoint restoration and audit
fields are added. TensorBoard version0/checkpoint directory retained so best
callback state survives; old event files retained and purge_step1350 hides the
discarded tail in the combined display. Per-attempt resolved config, identities,
training.log, status.json and launch.json live under runtime_repair/<arm>;
original startup/config-at-fit/status evidence archived there before replacing
the live pointers. Expected completion remains original last.ckpt/config_final
and training_complete, no autoeval. DO_NOT_RELAUNCH: YES. Terminate only the
paused fixed group after this preflight; verify its exit and GPU5 free before
launching that continuation once. Along remains running until its full checkpoint.

Fixed continuation launched ONCE: PID/PGID2928555, MASTER_PORT54349, physicalGPU5,
runtime_repair/fixed/launch.json and training.log. Old fixed PGID2917391 exited
fully after SIGTERM+SIGCONT (stopped.json); GPU5 was verified0MiB before launch.
Do not repeat launch. Verify resume state/finite updates/throughput next. Along
old PID2917390 remains active; controller2926677 will pause it only after a
verified complete epoch0 checkpoint. Recovery source is now frozen; do not edit
its files or change the running fixed configuration.

Fixed recovery verified through step1382 with finite gradients/loss, actual
updates and exact next-epoch first32 sample order. Model, AdamW, StepLR and AMP
state digests matched saved checkpoint at step1350/epoch1. Steady39s sample:
0.26315s/step, GPU5 mean54.67% (21–65%), vs4.954s/step and0.77% before.
Proof: runtime_repair/fixed/performance_window.json. Along at step1079 around
19:37 CST still needs its epoch0 checkpoint (estimated34min plus validation).
Do not use recursive checkpoint discovery: CPU regression test artifacts were
retained outside active runs at runtime_repair/test_artifacts/.
One-shot along continuation prepared in runtime_repair/continue_along_once.py:
wait for the pause controller's verified checkpoint, check common order/hash,
archive old audit artifacts, prepare the same runtime-only config delta, stop
only old PGID2917390, require full group exit/GPU4 free, then launch ONCE from
step1350 on the frozen recovery source. Command hx4 UID20240803
/workplace/conda/bin/python <cohort>/runtime_repair/continue_along_once.py,
CUDA_VISIBLE_DEVICES empty/OMP1, log along_continuation_controller.log; actual
controller PID is written to along_continuation_controller.json. Expected
along_continuation_launched.json plus per-arm launch.json/status.json. Maximum
wait90min; no retry/relaunch if a check fails. DO_NOT_RELAUNCH: YES. Parent must
verify actual restored state, first32 batches and throughput before final handoff.

Fixed first resumed full epoch verified: epoch1 order5400/hash5b18661a... equals
the registered descriptor order; last.ckpt at epoch1/step2700 includes RNG state
and both ModelCheckpoint callback directories remain original version0 paths.
Proof runtime_repair/fixed/full_epoch_verified.json. Do not repeat this check
unless a new failure requires it. Along continuation controller actualPID2929464.

### Preceding audit (superseded no-stop status by repair authorization above)

2026-10-23 runtime audit requested by user is complete; read RUNTIME_AUDIT.md.
Do not relaunch/terminate either job. Both original PIDs remain active, source
and configurations unchanged. At18:58:43–46 CST, TensorBoard steps763/1147,
epoch0, finite logged losses; recent7.462/4.954seconds per step. A39.2s/30-sample
window measured GPU4/5 mean0.83%/0.77%, with main-thread RPC waits19/30 and17/30.
The inherited detect_anomaly=true plus NFS source stack/stat queries is a
demonstrated overhead mechanism: isolated CPU correlation probe0.00949s off,
0.52511s on,1006stat calls/0.45141s; loss/gradients exactly equal. These probe
timings are NOT live whole-training attribution or a promised speedup. Live
ptrace stacks unavailable; no permission changes/injection were attempted.
All345 snapshot hashes and both config hashes match; first32batch sample_ids
and191shared-step metadata/LR records match. No epoch checkpoint exists yet.
Audit outputs: <cohort>/runtime_audit_20261023/. No production/frozen-source,
training/data/config changes, stop, restart or additional training occurred.
Later runtime correction should disable anomaly detection consistently in both
arms, but prior explicit no-stop instruction remains in force. First reconcile
actual checkpoint/process state and implement/test explicit resume semantics;
current harness/startup init-hash audit cannot simply restart a trained state.
Current task is ongoing training with abnormal throughput, not training_complete.

### Prior startup handoff

USER STOP CONDITION MET at Unix1792747452.511820 (2026-10-23 17:24:12 CST).
Both jobs are alive and passed normal-start verification; end interactive
experiment work now, leave both training jobs running. along PID2917390
verified at step12, fixed PID2917391 at step20; both rank0/world1, finite
losses/gradients and observed parameter updates. First losses0.08257876 and
0.08258113; first8 batches have identical sample_ids and the first input/label/
valid tensors share SHA256 b375b3835f635836c6bc79ba12d74c698a891a820409449958c15fe4b9a02f21.
Peak allocated memory4,143,940,096/3,943,038,464 bytes; nvidia-smi GPU4/5 memory
5524/5318MiB. This is startup health, not model-performance evidence.
Machine-readable proof: <cohort>/startup_verified.json; all exact command,
source/config/init/environment/PID identities retained. No job was stopped.
On a later resume, inspect these actual processes and per-arm status/terminal
artifacts first. Never relaunch an active/completed run. Evaluation is pending;
use TRAINING.md when both successful last checkpoints exist. No automatic eval,
threshold change, test inference, extra training or completion monitor added.

### Training launch record (completed)

Training launch was prepared as follows. Read TRAINING.md for the protocol and
stop condition. Cohort root runs/trajectory_feasibility_20261023/readout_training/;
source SHA256 cca1f9660503ac7985320bdb354b4850cbe4def8e48f323e7f53b8002f83d8c8,
345 frozen source/config/test hashes verified,15 focused tests passed,5 files
compiled. Public297 state tensors are identical across arms; all config values
except frequency offsets and run identity/path fields are equal. Parameter
counts along11,431,460/fixed11,424,600. Init files are random initialization,
not trained checkpoints; both load exactly through the production reader.
Launched two independent27-epoch/seed42 jobs, physicalGPU4/5, hx4 Python/workplace,
UID20240803. Commands: <cohort>/source/scripts/trajectory_readout_train.py
--run-dir <cohort>/along (GPU4), and --run-dir <cohort>/fixed (GPU5), from the
frozen source root. Each run has its own TMPDIR/MPLCONFIGDIR, training.log,
MASTER_PORT, launch.json and status.json. Expected completion: training_complete
plus last.ckpt/config_final.yaml; evaluation remains pending. DO_NOT_RELAUNCH: YES.
Latest prelaunch resource inspection: no trainer/coordinator; GPU4/5 idle0MiB.
Only a CPU config/hash check was active. Launch records must capture actual
PID/PGID/start time immediately. End this turn once BOTH normal startup files,
finite losses/gradients, parameter updates and matching initial batches are
verified; do not wait for training to finish or schedule additional work.
LAUNCHED ONCE: along PID/PGID2917390, physicalGPU4, MASTER_PORT57249,
Unix start1792747280.583078; fixed PID/PGID2917391, physicalGPU5,
MASTER_PORT42801, Unix start1792747280.621100. Both owned hx4 processes execute
the frozen source copy with /workplace/conda/bin/python3.9. Per-arm launch.json
records exact command/env/config/source/init identities and idle-resource
evidence. Startup verification is recorded above; a PID alone was not treated as success.
DO_NOT_RELAUNCH: YES. Do not stop these jobs when ending this turn.

2026-10-23 latest execution authorization: continue until the matched training
jobs have started normally, then end this turn; do not wait for completion.
Initial read-only hx4 ps/nvidia-smi: no trainer/coordinator; GPU4/5 idle0MiB.
Eligibility CPU job planned once: /workplace/conda/bin/python
scripts/trajectory_readout_eligibility.py --audit-root
runs/trajectory_feasibility_20261023. Frozen 64 train scenes (8 specified epochs
and8 blocks) plus120 validation pairs, B/C/D only, reuse motion p20 caches;
no test, model forward or optimization. Selection/config/generator identities
saved before rendering. Expected 4–8min; output
runs/trajectory_feasibility_20261023/readout_training/eligibility/result.json,
per-sample caches and attempt01.log. hx4 UID20240803, CUDA_VISIBLE_DEVICES="",
2 CPU threads, durable job-local TMPDIR/MPLCONFIGDIR. DO_NOT_RELAUNCH: YES.
Only missing per-sample caches may be resumed after verifying child exit and
the same source/selection; completed forwards/population probes stay reused.
Eligibility attempt01 PID/PGID2915132 exited during first-pair JSON writing:
one NumPy bool needed conversion to Python bool. Three generated sample caches
are valid and reused. Process absence verified; attempt01.log/launch.json and
selection/source identity retained. Analysis-only serialization repair; no
generator, target or selection change. Resume as attempt02, same command and
environment; launch-attempt02.json records identity, no duplicate live job.
Attempt02 PID/PGID2915373 completed in about162s; result.json exists and process
absence verified. All184 pairs/552 sample entries available, including reused
motion p20; no model forward/test. Train64:16 pairs change read cell,10 also
separate neighbor bracketing bins; validation120:34/23 respectively. Only7/11
pairs reach1Hz,0/1 reach2Hz. Valid off negatives preserved (train158/158).
Eight validation examples chosen by geometry before looking at raw spectra;
input_selection.json, input_observations.json and two figures cached. They show
both useful source differences and ambiguous/noisy sources; frequency support
separation is not proof of input observability. decision.json records TWO arms,
no scale/fusion/loss change, no further distribution tuning or model probes.
Fixed read uses existing A2 aligned fusion with offsets[0], hidden width28,
and omits the mathematically redundant singleton offset head. A new opt-in
training audit checks exact shared initialization, data order, finite startup
loss/gradients and actual parameter update. Current focused tests14 passed;
the subsequently added startup-audit test is next. No training launched yet.

Latest user request asks whether the observed phenomena warrant additional
training and requests the next plan. Read NEXT_PLAN.md first. Recommendation:
prepare one matched training comparison, after ONE bounded train/validation
data/reading-scale eligibility audit; do not require the old frozen checkpoint
to demonstrate weak-detection gains on the new distribution as a launch gate.
A post-training offset0 intervention is not an independently trained control.
Default: A2 learned read vs fixed-frequency read, same frozen compact_motion_v1,
seed42 and 27-epoch budget. Existing A1/disable_alignment changes the fusion
path and is not a coordinate-only control. Only if one necessary interface fix
is evidenced, retain its matched before/after pair plus at most one fixed-read
control (three runs total). Stop A2-S expansion; no-corr remains non-priority.
Next executable action is the single eligibility audit and minimal control
implementation/contract checks, NOT another completed coordinate probe.
The plan updates the prior overly restrictive reading of the frozen probe;
it does not rewrite its negative result. No training launch, new forward,
production/config edit or process termination occurred in this planning turn.
Planning handoff checks: task JSON parses, the three edited task records have
clean whitespace and resolving relative links, git diff --check passes, and
the original checkout remains clean at4cea55f. Documentation-only change;
completed numerical tests were reused rather than rerun.

### Completed coordinate probe (historical execution record)

Stage 1 remains complete. User subsequently authorized continued progress after
aligning the modeling/scenario discussion. ALIGNMENT.md fixes the problem map
and a single next diagnostic before viewing its results: A2 learned-offset vs
offset0 readout on cached validation p0/p1/p2 and compact-motion p20 only.
At most20 full forwards; reuse encoder features for the intervention and a
decoder identity replay. No new dataset, test selection, threshold, optimizer,
training or A2-S extension. Old caches lack the required intermediate features.
Do not rerun population generation, residual-removal probes or timing.

The registered diagnostic is complete; read COORDINATE_PROBE.md for the new
result, and ALIGNMENT.md for the preceding problem map and decision rules.
Stop expanding the present A2-S combination. Coordinate selection affects
outputs, but no additional dynamic weak-frame detection was demonstrated;
do not select a new scale/fusion change or launch training from this result.
Any further mechanism work must first distinguish input/representation
separability on fixed development data. No new forward is pending in this probe.
Environment hx4 Python/workplace, physicalGPU4. Outputs at
runs/trajectory_feasibility_20261023/coordinate_probe/. DO_NOT_RELAUNCH: YES.
Terminal artifacts exist: result.pt, result.json, core_table.csv and two
preselected paired figures. Attempts/logs must be retained; use
cached tensors for summary/plot repairs, never duplicate completed forwards.

Prelaunch checks: three new deterministic CPU tests passed (4.71s); all338
stage-1 source/config/test hashes still match. No production code changed.
Planned command (once, attempt01.log, expected <2min): hx4 UID20240803,
CUDA_VISIBLE_DEVICES=4, OMP_NUM_THREADS=MKL_NUM_THREADS=2, job-local TMPDIR and
MPLCONFIGDIR; /workplace/conda/bin/python scripts/trajectory_coordinate_probe.py
--audit-root runs/trajectory_feasibility_20261023 --device cuda:0.
protocol.json pins checkpoint/config/input/reference-logit/script hashes before
the first forward; launch-<pid>.json records the actual PID/PGID/start time.
Per-scene caches retain completed forwards even if replay/summary fails.

Execution completed once: PID/PGID2911978, Unix start1792743531.894789,
host session92615 exited0; 20 full forwards, 9.23s load/inference/state checks
plus CPU scoring/plotting. A2 checkpoint all keys matched. All20 original/cache
and original/decoder-replay logits exactly equal; original lag logits and Drift
unchanged; all parameters/buffers unchanged. No backward/optimizer/training.
Process check after completion found no exp_lite training or probe. hx4 lacks
rg; process filtering was successfully done on the host from docker exec ps.
Legacy weak pair mean33.33% learned vs16.67% offset0, but its changed p1-C weak
hit has unresolved neighbor support and zero strong-neighbor detections.
Compact-motion p20 weak50% vs50%; weak-frame peak202Hz is1.3757Hz from target,
and its strong neighbor is missed in both modes. Extra strong-line hits occur
at other frames. Null/off remain boundary checks; no threshold/data changes.

Final handoff: three focused tests passed; two new Python files compiled;
338 previous source hashes and20 exact cache/decoder replays verified;
28 weak-event records reconcile with the existing evaluator's scene counts;
seven local report links resolve with the documented host/container mount map.
git diff --check and new-file whitespace checks produced no errors. Original
checkout remains clean at4cea55f; physicalGPU4 idle0MiB. New script/test source
snapshots, source_manifest.json, validation.json and a325-line code-only
coordinate_probe.patch are in coordinate_probe/. No commit/push. Only the
research alignment/result/checkpoint records and the scoped diagnostic tool/
tests were added in this continuation; previous user/agent edits are preserved.

## Stage-1 execution record (completed)

Current user steering: stage 1 only, no training. Reuse frozen A2/A2-S, old
test metrics and three fixed legacy validation pairs. No-corr is not a blocker
or priority. REPORT.md is the preceding audit, not the final stage-1 decision.
Complete population displacement/collision/coverage statistics on the original
120 test pair_ids, using the shared target builder and equal pair weighting.
Separate data excitation, candidate ambiguity and output response. Do not infer
a unique mechanism failure or a trajectory-vs-fixed-frequency advantage from
the old aggregate comparison. The opt-in motion data stays outside this stage.

Population audit plan (frozen before seeing results): signed raw lags
[-32,-16,-8,-4,4,8,16,32], target weak frames B/C and true-off D; stratify by
the original target track_type. Report pair means and between-pair quantiles,
coarse event cells including events not at their center, overlap of same/neighbor
offset supports, and exact final target coverage plus reasons from the builder.
Reuse existing detection outcomes and validation predictions, no new inference.
All missing full-test attention/residual/width/strong-neighbor metrics stay
explicitly missing. No thresholds or data distributions are changed.

CPU job: hx4 /workplace/conda/bin/python, CUDA_VISIBLE_DEVICES="", 2 Torch
threads; source /data/gpfs/huangxian/cds/exp_lite. Outputs and logs under
runs/trajectory_feasibility_20261023/stage1_population/. Planned command:
`scripts/trajectory_population_audit.py --audit-root runs/trajectory_feasibility_20261023 --original /workplace/exp_lite/runs/v4_mainline`.
Input seed/config/manifest identities come from the frozen audit; test scene
seed recipes must equal the original test.jsonl. Estimated CPU runtime 2–10 min.
Expected terminal artifact: stage1_population/population.json. Per-pair caches
are resumable; an existing terminal artifact must never trigger regeneration.
DO_NOT_RELAUNCH: YES. Launched once: hx4 Python PID 2905551, Unix start time
1792738456.7064831; host exec session 91659. Log: stage1_population/population.log.
600 test recipes verified before reconstruction. Focused tests: 23 target/
diagnostic tests and 2 new population tests passed on CPU, no GPU use.
Latest read-only process check: no exp_lite train/coordinator; GPU4/5 idle;
GPU0 has unrelated activity and is outside the allocation.

Population CPU job completed successfully in 241.4 s: population.json and
core_table.csv exist, process exited. 120 pairs / 360 B/C/D labels, zero model
forwards. Only test p10, p71, p109 have any valid weak-frame displacement >=2 Hz
at the configured lags. All three were selected from geometry alone before
examining their individual model outcomes. This is a necessary missing regime
in the old val p0/p1/p2 cache, so the earlier zero-new-inference plan is revised:
freeze exactly these three existing test pairs and run B/C/D once per model
(18 forwards total), plus cached-feature residual removal. Capture spatial lag
weights as well as conditional offset/null probabilities. No optimizer/backward,
no calibration, no new data distribution, and no further sample selection.
Use hx4 physical GPU4 after rechecking allocation. Planned output
stage1_population/dynamic_probe/{selection.json,A2.pt,A2-S.pt,audit.json}; command
`scripts/trajectory_dynamic_probe.py --audit-root runs/trajectory_feasibility_20261023 --device cuda:0`.
Expected duration <2 min. DO_NOT_RELAUNCH: YES; completion guard and per-model
caches prevent duplicate forwards. Launched once, hx4 PID/PGID 2906356, Unix
start 1792739095.0411673, host exec session 6309. GPU4 UUID
GPU-13322c39-2899-c105-1119-d94f51d10dfb was idle (2 MiB) immediately before launch.
Log: stage1_population/dynamic_probe.log. Both checkpoint/config hashes are
checked against frozen_models before each load; all state-dict keys matched.

Dynamic probe completed in 27.8 s; both caches and audit.json exist, PID exited.
Exactly 18 model forwards plus decoder-only residual removal, no backward or
optimizer. All logits finite. Weak/off counts match original test; 7/18 scenes
have 1–2 line-frame differences in matched/unmatched counts. Cause unconfirmed;
keep old test metrics in the main table and disclose probe differences.
Cached readout attempt01 failed on a shadowed path variable; fixed and rerendered
from existing tensors only. No duplicate forward. Figures distinguish target
and neighbor roles and show actual lag-weighted masses on the dynamic pairs.

Stage-1 source snapshot: a745f2ec86403bb6f43cca104c47dd642e8e9047acd61751304dafe11fa00c6b
(338 Python/YAML files under src, scripts, config, tests); source_manifest.json
and source/ under stage1_population. stage1_incremental.patch is against the
preceding frozen source. Main table: core_table.csv; full pair denominators:
population.json; selected 3-pair evidence: dynamic_probe/. No training-data or
inference-model change in this stage. STAGE1.md contains missing-evidence list,
the one core stratified table and paired figures. Do not infer a unique decoder
failure from a query whose coarse center is outside the one-frame weak event.
Final verification: 338 current/frozen file hashes, 8 changed Python files
compiled, 2880 pair/variant/lag count checks, all report links, and git diff
--check passed (validation.json). Original checkout remains clean at4cea55f.
No exp_lite train/coordinator/probe process remains; allocated GPU4 is idle.

## Completed evidence

- All output: `runs/trajectory_feasibility_20261023/`; report is the canonical
  scientific readout, not the unrelated older continuation report.
- Pure model inference: first three legacy val pairs (15 samples), then first
  geometry-selected compact-motion val pair p20 (5 samples), A2/A2-S only.
  Decoder-only removal probe reuses features. One cold-backward timing batch.
- Data/target tests passed (15-item and 22-item groups overlap); 15 old rendered
  samples and target/loss outputs bitwise unchanged, 20 legacy bump seeds equal.
- Historical test metrics reused, 120 D labels regenerated only to recover the
  missing background-pixel FAR denominator. No new test model forwards.
- Frozen source SHA256:
  `37bf08702c5e289decff7310752550784489453eb6dc24103828be8ee33d9ee4`.
  No commit/push. Original checkout remains clean at4cea55f.
- Audit attempt01 failed before model forward (dict cfg access); preserved log,
  fixed interface, reused cached samples. Completed attempt02 and motion probe
  terminal artifacts supersede shell/session identifiers as completion evidence.
- Resource deviation: the 15-test group did not mask CUDA and its existing
  full-size forward test used default GPU0. It exited; no training was started.
  Later CPU tests explicitly used CUDA_VISIBLE_DEVICES=""; all checkpoint
  probes used physical GPU4. Final ps/nvidia-smi found no related leftovers.
  Do not repeat the full-size test; always set the device even for pytest.

Still unproved: a unique causal bottleneck, a beneficial core change, matched
training comparison, no-corr effect, and trajectory-specific advantage over
ordinary temporal aggregation. Do not call this a completed new method.
