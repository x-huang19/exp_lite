# Execution

1. 冻结P5预算与旧配置，读取数据/模型/训练规范。
2. v4数据与物理状态、固定背景配对、metadata和隔离manifest。
3. 共用evaluation字段与逐分量配对评价。
4. A2-S和唯一corr loss，单次crop。
5. hx4 物理标签、隔离、前反向检查；随后正式匹配预算训练。
6. 统一val冻结阈值/test，成本与有限诊断，结果文档保留失败与缺口。

不追加证书、重复短跑或测试集调参。

## 2026-10-22 execution state

- Data/model/evaluation implemented; initial hx4 physical-label/split-isolation/full256 FP16 forward/backward check passed (4.137GB peak).
- Preserved startup attempt01 failures at batch30 (bounded base scene retry missing), fixed with existing deterministic-retry principle. Correspondence collision/off conflicts corrected, focused regressions passed.
- Formal seed42 A2/GPU4 and A2-S/GPU5 relaunched under /workplace/conda (torch2.0.1+cu117, PL2.0.9, same as old P5 logs). Existing HMM evaluation is running on CPU.
- Frozen manifests and runtime results: runs/v4_mainline/data/manifest.json, runs/v4_mainline/unified_results.json, runs/v4_mainline/results.md. No model benefit claimed before completed test.
- Task remains in_progress until runs and evidence-based result analysis complete; do not archive on code completion.

## 2026-10-23 execution state

- Fixed matplotlib `set_xticks`/`set_yticks` API compatibility in `scripts/v4_mainline_evaluate.py` (line 140/142) for matplotlib 3.4.3.
- Completed formal test evaluation for `V4_MAINLINE_A2-S_seed42` on existing 27-epoch checkpoint (`last.ckpt`); status settled to `complete`. All metrics, validation, cost, and diagnostic figures (`figures/correspondence.png`) generated and frozen.
- Regenerated `runs/v4_mainline/results.md` and `runs/v4_mainline/unified_results.json`.
- First matched pair reading (seed 42, matched budget):
  - Weak frame recall: A2-S = 0.2445 vs A2 = 0.2335 (Δ = +0.0110; HMM baseline = 0.1618).
  - Weak-strong neighbor mismatch ratio: A2-S = 0.5257 vs A2 = 0.5331 (Δ = -0.0074).
  - Off false fill ratio: A2-S = 0.0294 vs A2 = 0.0221 (Δ = +0.0074; HMM baseline = 0.0368).
  - Frequency MAE: A2-S = 0.5726 Hz vs A2 = 0.5573 Hz (Δ = +0.0153 Hz; HMM baseline = 0.7098 Hz).
  - Cost: A2-S peak memory 3.852 GiB (vs A2 3.676 GiB), forward+backward 3615.91 ms (vs A2 900.56 ms).
- Task remains in_progress pending remaining cohort seeds (6/7777 and no-corr control).
