# Local position supervision: controlled comparison completed

2026-10-27. One seed42 feasibility result. **Negative screening result: do not
adopt this Lpos increment; retain matched-fixed.** Weak detection and localization
did not improve jointly. No second training, weight search or new module follows.
Historical test remains development evidence, not an independent test set.

## Fixed comparison and implementation

Treatment is exactly `L_original + 0.005 * Lpos`, radius1Hz. The original local
pixel BCE(weight0.05), segmentation loss and fixed-frequency network remain;
line_balanced is disabled. No prediction head, attention, offset, inference GT,
data or optimization change. A2 already contains correlation/soft alignment;
this baseline is not described as devoid of line-aware capability.

For each eligible line i/frame t, with physical bins `f_k=origin+k*df`, use
`W_it={k: |f_k-f_it|<=1Hz}`, `p_itk=sigmoid(z_seg)/sum_W sigmoid(z_seg)`,
`mu_it=sum_W f_k*p_itk`. `Lpos` is the mean of `((mu_it-f_it)/1Hz)^2`, first
across eligible frames of each line, then across eligible lines. Stable local
logsigmoid normalization is used. Skip physical support overlap(distance<=2Hz),
unknown/boundary/off, invalid or truncated windows, absent positive target cells,
out-of-band and fewer-than-two-bin positions. Empty sets give graph-connected0.
Training and offline coverage share `local_frequency_masks`; no imposed valley
or other-active-line negative. Background/off/H0 retain original supervision.

Exact saved initialization and first input/label/valid batch match the baseline.
All27 actual epoch-order records match, each5400samples. Same batch4,12workers,
AdamW3e-5, StepLR/curriculum, AMP16,27epochs/36450steps. Both preselected **last**
checkpoints are epoch26/step36450. Treatment checkpoint contains full model,
optimizer, scheduler, scaler and RNG; no training restart or extra optimization.
Fixed version is exp d2052f5 plus the controlled uncommitted diff; actual trained
source/config are immutable under the run's `source/` and `resolved_config.yaml`.

Main source edits: `src/loss/bi_eg_pglg_loss.py` separates the default-off
`loss.position` from line balancing and extracts the common mask builder;
`src/model/BiEGTrajLGNet.py` and `src/task/LineSpecDetec.py` pass cropped metadata
only to the loss; `config/model/bi_eg_traj_lg.yaml` documents the defaults.
Training/evaluation and cache analysis use `scripts/trajectory_position_experiment.py`
and `scripts/trajectory_position_results.py`.

## Core result table

Each split contains600samples/120pairs. Except FAR, rates are computed within
pair then averaged equally across pairs. Weak recall pools B/C within each pair.
Connected threshold runs yield one argmax candidate each; the original2Hz global
one-to-one matcher is unchanged. A middle peak cannot hit two lines. Conditional
MAEs exclude unmatched; common MAE/width use exactly the same matched weak frames
in both models(51pairs). This intersection differs from the old along/fixed
comparison, so its common-MAE baseline value need not equal that old report.

| Metric | matched-fixed | +0.005 Lpos |
|---|---:|---:|
| Validation-frozen threshold | 0.7927 | 0.7914 |
| Validation background FAR | 0.000999861 | 0.000999391 |
| Dev weak recall B+C | 26.250% | 26.458% |
| B weak recall | 10.000% | 10.000% |
| C weak recall | 42.500% | 42.917% |
| Weak unmatched | 73.750% | 73.542% |
| All-line unmatched(A/B/C/D combined within pair) | 69.119% | 69.308% |
| Common matched weak frequency MAE | **0.954496Hz** | **0.954496Hz** |
| Own matched weak MAE(different sets:51/53pairs) | 0.958894Hz | 0.949922Hz |
| Common matched weak run width | 1.058824bins | 1.068627bins |
| C strong neighbor retention, all active frames | 15.433% | 15.404% |
| C strong neighbor retention at weak frames | 15.000% | 15.000% |
| C both lines retained at weak frames | 3.333% | 3.333% |
| C neighbor-interference proxy | 45.833% | 45.833% |
| D true-off false-fill | 3.333% | 3.333% |
| H0 scene false alarm | 3/120=2.500% | 3/120=2.500% |
| Dev actual background FAR | 29784/38222879=0.000779219 | 29829/38222879=0.000780396 |
| H0 pixel FAR | 76/7864320 | 80/7864320 |

Both thresholds independently reproduce the same frozen validation10000-bin
smallest admissible conservative edge, strict `>` tie rule, target FAR<=0.001.
Validation negatives38250301, FP38245/38227. New threshold was saved before new
dev-test inference. Actual dev FARs are reported, not claimed identical.

Weak recall delta is **+0.208pp**, pair-bootstrap95% interval
**[-0.208,+0.729]pp**(120pairs,10000resamples, fixed seed20261026). Two pairs
improve(p26,p95), one worsens(p118),117unchanged. Raw B hits34/272 in both;
C113/272 to114/272. These frames are not independent replicates. Common matched
MAE delta is exactly0 in this sample; the lower own-set MAE is not a demonstrated
localization improvement. Width grows slightly without common-frequency benefit.
Neighbor proxy is a detection-interference diagnostic, never an identity-swap rate.

## The single prescribed mask stratum

Coverage includes every actual eligibility condition above, not only spacing.
Both classes remain in the120pair overall recall denominator. Frame-weighted
coverage is B223/272=**81.99%**, C59/272=**21.69%**; skipped B49,C213.
Pair-mean coverage is B83.33%,C25.00%; weighting explains the difference. Do not
substitute the prior all-validation77.87% coverage for difficult weak frames.

| Weak stratum B+C | Contributing pairs | Recall fixed -> Lpos | Common MAE fixed -> Lpos |
|---|---:|---:|---:|
| Covered | 100 | 8.500% -> 8.500% | 0.945042 -> 0.945042Hz(9pairs) |
| Skipped | 90 | 51.667% -> 52.222% | 0.939959 -> 0.939959Hz(49pairs) |

Conditional rows exclude only pairs with no frames in that class; they are not
averaged together to reconstruct the overall result. Overall-denominator recall
contributions are covered4.167% in both, skipped22.083%->22.292%, which sum to
26.250%->26.458%. C covered recall6.667%->6.667%(30pairs), C skipped
54.444%->55.000%(90pairs). There is no covered-stratum detection/location gain.
Low C coverage is an observed applicability limit, not proof of the unique cause
of failure; supervised frames can also influence other outputs through training.

## Old-distribution regression

Same old600samples/120pairs, reused baseline caches and new validation thresholds;
input, label and valid tensors match bitwise for all samples. Weak recall
23.438%->24.167%, B4.167%->6.458%, **C42.708%->41.875%**. Common MAE stays
0.972051Hz; all-line unmatched69.141%->69.394%. C neighbor15.723%->15.671%,
both-at-weak0.833% in both, interference proxy51.667%->52.083%.
**D false-fill1.667%->2.292%**, raw6/272->9/272. H0 scenes2/120 in both,
H0 pixel FP61->64. Background FAR28780/38222545=0.000752959 to
28305/38222545=0.000740532. Thus the weak-mean increase does not establish a
clean regression benefit, and a false-fill tradeoff is present. No threshold
was tuned on this set; no new distributions were added.

## Cost, repair and artifacts

Same hx4 A40 GPU5, workplace Python3.9.7/Torch2.0.1/Lightning2.0.9 runtime. Treatment training
14846.24seconds=**4.124h** including data/validation/checkpoint waits. From8412
within-epoch event intervals per model at matched steps>=2700, median
seconds/step0.266280->0.297891(**+11.87%**). These observed step times include
data waits and differ in wall-clock session; they do not isolate pure Lpos kernel
cost. Baseline wall time11912.74s is only its recovery portion and excludes its
initial anomaly-slowed epoch/rolled-back tail; do not call it total baseline cost.
Both models11424600parameters. Startup peak allocated bytes3943038464->3943070720
(about3.94GB each). Inference architecture unchanged; cached evaluator timings
include I/O and are not a pure inference-speed benchmark.

Training succeeded, then the initial worker's old-distribution path lookup used
the frozen source directory as repository root and failed. Fixed only the artifact
reader using recorded absolute paths with scoped verified-mount resolution.
Prior status/logs/source preserved. All four preferred A100s were actually busy
on2026-10-27, so the missing600sample regression forward used the idle hx4 GPU5,
same FP32 environment as original evaluation. No training replay. Hash checks
confirm original threshold/validation/dev-test metrics were not rewritten.
Repair identity/tests/verification are under `evaluation_repair_20261027/`.

Correctness: prelaunch34tests passed/1existing GPU skip, supplemental wiring and
bootstrap9passed, path repair2passed. Loss-off exact old values/logs/gradients,
position-only local-BCE gradient equality, crop/origin, overlap/off/H0 and finite
FP32/FP16 gradients covered. Actual offline per-pair weak counts match the original
evaluator for both models and both splits. All samples/inputs/labels/valid match;
validation quantiles independently reproduced. No new mechanism probes.

Run root: `runs/trajectory_feasibility_20261023/position_supervision_20261026/`.
Retain source/config, last checkpoint, prediction caches for val/test/legacy,
`results/core_table.csv`, `core_results.json`, `legacy_results.json`, `verification.json`
and `figures/selection.json`. No large intermediate features were exported.
Figures follow the predeclared maximum gain/minimum delta/first unchanged rule:
p26,p118,p0, each B/C/D. Red contours are frozen thresholds, black crosses actual
final connected-run peaks; cyan target/orange neighbor/magenta true-off. Initial
contour-only figures are preserved separately; refined plots use identical caches
and selection, no rescoring. p26 is a local gain example, not successful joint
retention; p118 shows a C weak detection lost; p0 is unchanged.

## Conclusion and sole next step

At this fixed data/seed/budget, Lpos does **not** satisfy joint weak detection and
localization improvement. This is neither a localization-only success nor evidence
that more modules/weights are required. No new weak benefit in covered frames,
unchanged common MAE, slightly wider outputs, unchanged dual retention and the
old-distribution false-fill increase support stopping this candidate. Pair
intervals describe this fixed run's paired scenes, not cross-seed stability.

**Next step: retain matched-fixed and record this increment as a negative result;
do not train another round.** All required comparison stages are complete.

Delivery2026-10-27: user authorized committing/pushing code, this negative result
and bounded necessary caches to exp. See `evidence/lpos-controlled-20261027/README.md`
and manifest. Full checkpoints/predictions stay in the durable run; selected
original-precision cache windows and validation histograms enable the stated
offline checks. Delivery adds no model forward, training or scientific change.
