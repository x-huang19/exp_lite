# Execution checkpoint — continuation 2026-10-22

## Latest progress inspection: 2026-10-22 20:58 Asia/Shanghai

Read-only original-run inspection confirms advancing first seed42 training:
A2 completed22/27 epochs, current epoch23 batch1095/1350, checkpoint
epoch21/step29700; A2-S completed10/27, current epoch11 batch1211/1350,
checkpoint epoch9/step13500. Latest displayed train losses .0223/.0937 are
finite. Compared with17:55, completed epochs advanced9/4 respectively.
Original coordinator2784147 and training2784156/2784157 are present in ps;
exe access for those old processes is permission-limited, not proof of exit.
Continuation2807967 remains live/waiting_original_coordinator. CAU has not
started; only HMM terminal metrics exist. No learned-model benefit can yet
be concluded. No training was launched, stopped or restarted this inspection.

Evidence: runs/v4_followup/runtime_inspections/20261022T125821Z.json;
unified report refreshed with prior versions preserved. Real input remains
20–275Hz. Next action: inspect terminal artifacts when original queue advances;
reuse the existing continuation, never launch a second queue.

DO_NOT_RELAUNCH: YES

## Latest user update: real input starts20Hz (2026-10-22 18:16)

The user explicitly selected **real model input20–275Hz,256 bins/1Hz**.
Simulation training stays0–255Hz. Physical frequencies remain physical in
metadata; labels, L_corr cells, candidate center/interval matching and plots
use frequency_origin_hz. A49Hz line is column29, not49, in the real input.
No resize, backbone/search-range change, retraining or threshold change.

- Latest real chain: runs/v4_followup/real20/. Earlier0Hz real/ artifacts stay
  untouched as historical evidence; do not mix those versions.
- Four verified decoded waveforms were reused, without SIO reread. Rebuilt60
  paired samples and native/injection qualitative figures use20–275Hz. The
  physical reference bands remain180–195Hz negatives/48–50Hz provisional native
  reference, independent of model output. Other native frequencies are unknown.
- Eleven focused origin/data/evaluation/loss checks passed. All60 real20
  samples preserve the exact overlapping spectral values with the earlier
  crop, correct physical labels, fixed background and unknown masks. The
  nominal-24dB uses whole-waveform power before cropping, not input-band SNR;
  do not claim equal difficulty from the nominal number.
- Only the owned waiting PID2806028/tail2806041 were stopped and superseded
  before any new GPU training. Evidence kept in queue_versions/pre20hz/.
  Original coordinator2784147 and training2784156/2784157 stayed live.
- **Active waiting continuation PID2807967**, owning UID20240803 verified live
  at10:16:31UTC. It waits original coordinator2784147 and uses explicit
  --real-root .../runs/v4_followup/real20. Do not start another continuation.
- Frozen source: source_20261022_v3_20hz/,291 files/2.275MB, SHA256
 4863432dbf8e0f0e33990b540024c0a4e6ac616743a3bd4bca2c95d1782b5585,
  base e2d2647, uncommitted snapshot. Evaluation version is
  v4-20261022-physical-frequency-v3. The v2 source/queue descriptions below are
  retained historical state and are superseded for real-data execution.

Remaining scientific limitations are unchanged: CAU S4 auxiliary details are
unverified; terminal common-budget checkpoints/val thresholds are pending;
native references permit qualitative figures only. No new allocation/model/
ablation/search is authorized by the frequency update.

Task remains in_progress. No completed learned-model common-budget comparison
or trusted native quantitative gain is claimed. New source is uncommitted;
remote exp remains e2d2647. Do not commit/push without a new request.

DO_NOT_RELAUNCH: YES

## Original queue inspected at 2026-10-22 17:55:43 Asia/Shanghai

| Run | Completed epochs | Current epoch (one-based)/batch | Last checkpoint epoch/step |
|---|---|---|---|
| A2 seed42 GPU4 | 13/27 | 14 / 165 of1350 | 12 /17550 |
| A2-S seed42 GPU5 | 6/27 | 7 /300 of1350 | 5 /8100 |

Coordinator PID2784147 and training roots2784156/2784157 are live in hx4 using
/workplace/conda/bin/python. No learned terminal evaluation exists. Original
checkout remains clean at3438846; no old source, running process, queue or
checkpoint was changed/restarted. Preserve its working-tree launch provenance
and implementation d81a068 in the frozen data manifest.

Evidence: cds/exp_lite/runs/v4_followup/runtime_inspection.json and timestamped
runtime_inspections/. Verify processes as their owning UID: hx4 root lacks
ptrace permission to read another UID's exe/cwd; an error is not process exit.
The initial new-queue root probe and corrected owning-UID observation are kept.

## Implemented and checked

- Validation metadata now reaches L_corr; missing metadata raises while H0
  empty tracks remain legitimate. GT never enters network forward; one crop.
- Real joint offset/null entropy; component-ID/floor/coarse-center diagnostics
  reuse the target builder and its masks. A deterministic edge example fixes
  unsupported interpolation weights by renormalizing legal support. The old
  frozen training code is retained; no default retraining.
- Frozen existing A2-S epoch4/step6750 under diagnostics/A2-S-seed42-epoch4/.
  Four val losses=.34774/.34792/.27981/.34411. B/C each have7 valid event queries;
  C's same/neighbor supports overlap in all7. D's one-frame off has0 valid/7
  ignored queries because of mixed coarse cells. Separate null-query mass is
  not physical-off accuracy. No mechanism/benefit claim follows from these few
  queries. Cache supports redraw without redoing model validation.
- CAU-Net论文复现:7 TCMs with the paper's four branches/gated fusion, noise-aware
  input enhancement,8/16/32/64 stages, SE/spatial/skip attention, WBCE+Dice.
  Main text Tables2/3 verified; no author code located. Official S4 download
 403/429 blocked. Auxiliary choices and172057 vs reported~171600 parameters
  remain explicit limitations in research/cau-reproduction.md. Author weights
  are not a prerequisite; do not claim exact author code or original system.
- Focused model/metadata/edge/config, data/shared-evaluator, report-history and
  no-duplicate tests pass. One full256 CAU CPU forward/backward was performed;
  no additional smoke training. Changed Python files compile; diff --check
  passes. Matplotlib tick API and NumPy metadata serialization were repaired
  as tool issues, without training restarts. New H0 topk accumulator is fixed;
  old HMM results are reused, with its invalid8.0 diagnostic excluded.

## Real chain under runs/v4_followup/real

Read-only existing cds/3d_query SIO reader SHA256
30d699b7b82d887af1f91635ef771951cf23c6a9f286bc0d6db4931106b627b9;
code/cache/tasks unchanged. Its existing pycache remains dated2026-09-14;
the tool compiles it in memory to avoid future writes there. Both North
recordings are big-endian int16,27 channels; official metadata gives3276.8Hz,
UTC event starts, and lengths3000s/3900.0003s. Four nonoverlapping256s clips
were resampled625/1024 to2000Hz, with the same1Hz/1s frontend and no resize.

S5 external val/S59 external test; South is not another independent event.
Twelve paired injections/60 samples reuse four clips. Nonzero weak, true-off,
fixed background/neighbor and unknown contracts passed actual-data checks.
Only raw-reviewed180–195Hz is used as a limited native-negative band; other
native frequencies stay unknown. noise_seed was corrected toNone for measured
backgrounds without changing inputs/labels/masks. Native48–50Hz reference bands
were made before predictions, remain provisional/non-expert, and permit no
trusted native quantitative claim. Frozen epoch4 native/injection figures exist.
Full-budget semi-synthetic metrics wait for terminal checkpoints and frozen
simulation-val thresholds, independently of incomplete native labels.

## One waiting continuation, no new GPU training yet

PID2806028 (UID20240803) verified live; state=waiting_original_coordinator,
waiting on2784147 via GNU tail. Command/status/log:
runs/v4_followup/{continuation_status.json,continuation.log}.

Frozen new source: runs/v4_followup/source_20261022_v2/,291 files/2.27MB;
SHA2569f672aea9d99f0287631e86fd4b5d11369d04f732841138036f3a077049a9086,
base e2d2647, explicitly uncommitted snapshot. Do not edit it or start a second
continuation. It waits original coordinator and occupied GPUs4/5, then reuses
successful original training/checkpoints and supplements v2 evaluation only.
Original evaluation may fail on the old Matplotlib call; that does not invalidate
completed training. Failed/incomplete training is never automatically restarted.

Order: existing A2/A2-S42 -> CAU42 -> one no-corr42 -> common A2/A2-S6+CAU6 ->
common7777+CAU7777. Already trained rows are reused; only unstarted original
planned rows retain their original training source. No old cohort relaunch.
Each terminal principal gets common v2 evaluation, frozen-threshold external
metrics and seed42 native qualitative output. CAU S4 choices remain disclosed.

Unified document: runs/v4_followup/results.md; structured unified_results.json;
external_status.json plus actual status/artifact discovery, never static missing
claims. Original reports copied to original_evidence_20261022/; every new report
version kept in report_history/. Current source/config/checkpoint/evaluation
identities are separate. No FBR/memory/restore, range/threshold/hyperparameter
search, new ablations/models, allocation expansion or 3d_query changes.

NEXT ACTION: inspect actual original and continuation state on resume; do not
launch another queue. Review first terminal common-seed evidence when available.
S4 details and reliable native references are specific remaining limitations.

---

# Historical checkpoint — 2026-10-22 16:55 Asia/Shanghai

The following is retained historical evidence; its pending/missing wording is
superseded by the continuation above and artifact-derived unified report.

## Current state

Implementation and migration are complete; formal experiments are still in progress. The migrated Git exp branch was pushed at e2d2647. The live cohort remains in the original checkout and was not moved or restarted during migration.

DO_NOT_RELAUNCH: YES

- Selected runtime: hx4, /workplace/conda/bin/python, GPUs 4/5 only.
- Original host run root: /data/home/huangxian/exp_lite/runs/v4_mainline
- Original container run root: /workplace/exp_lite/runs/v4_mainline
- Coordinator PID at inspection: 2784147. Training root PIDs: A2=2784156, A2-S=2784157. Always reconcile process state before acting on recorded PIDs.
- Both runs retain state=training. Latest bounded log tails show advancing batches, finite displayed loss and no recent exception.

| Run | Completed epochs | Current epoch (one-based) | Batch snapshot | Last checkpoint epoch (zero-based) / step |
| --- | --- | --- | --- | --- |
| A2 seed42, GPU4 | 10 / 27 | 11 | 49 / 1350 | 9 / 13500 |
| A2-S seed42, GPU5 | 4 / 27 | 5 | 1064 / 1350 | 3 / 5400 |

The checkpoints were read on CPU to verify epoch/global_step. This is stronger evidence than the unchanged state=training status alone. No terminal config_final.yaml or learned-model test metrics have been produced yet. Intermediate validation scores are from unequal training stages and do not establish an architecture ranking.

## Completed evidence

The existing HMM completed val and test, each 600 samples. Test contains 120 paired scenes with A/B/C/D/H0 variants. Its terminal artifacts are HMM/eval/hmm/{metrics.json,validation.json,threshold.json,figures/} under the original run root.

- Weak-frame recall: 16.18% (B: 6.62%; C: 25.74%).
- Frequency MAE among matched line frames: 0.710 Hz; unmatched line-frame ratio: 81.45%.
- Near-strong-line mismatch ratio: 34.93%.
- True-off false fill: 10 / 272 = 3.68%.
- Exact F1: 0.0976; tolerant F1@2bin: 0.2869.
- CPU test inference time: 477.35 seconds / 600 samples.
- Three finite diagnostic figures exist: paired-scenes.png, weak-off.png, neighbor-profile.png.

These HMM metrics use the existing binary detector's native operating point. Its approximate test background pixel FAR is 1.50%, not the learned-model val calibration target of 0.10%; it is a native-baseline diagnostic, not an equal-FAR advantage claim. The frequency error is conditional on matching and must remain paired with the large unmatched ratio. The shared test metadata reports 100% eligible correspondence-domain coverage at the configured lags and about 7.43% raw-frame L3 frequency-cell collisions; these describe this population, not a demonstrated A2-S benefit.

## Pending

- Finish both 27-epoch seed42 runs, calibrate thresholds on fixed val and evaluate frozen test with the existing scripts.
- The existing coordinator already queues one seed42 A2-S-no-corr run, then common seeds 6 and 7777. No additional variants or restarts are needed for this status request.
- CAU author implementation and verified native-real/background decoding/labels remain missing.
- HMM h0_topk_prob_mean is outside a probability range (8.0); do not use that auxiliary diagnostic as evidence. Review its accumulator/normalization when integrating formal metrics; no main-run interruption is warranted by that diagnostic alone.
- Initial failed startup attempts and their missing-scene-retry fix remain preserved under failed_attempts/startup-01. No new recent failure was observed.

## NEXT ACTION

Wait for successful strict seed42 completion in the original cohort, then inspect terminal evaluation artifacts and the frozen val threshold. Do not duplicate the queue from the migrated repository. Handle an actual process/artifact failure if one appears; do not change thresholds, budgets or scientific scope based on partial validation.
