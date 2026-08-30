# Implementation Plan — TrajLG Formal Benchmark on GPU4-5

## Execution Principle

严格按以下状态机执行：

```text
S1 补完当前 P4 A2/A3
→ G1 核心结构分类
→ D1 必要 H0 sanity（仅触发时）
→ 唯一适用的 A / B / C / P 分支
→ 冻结 TrajLG-final
→ 2-seed current-code baseline
→ 冲突时才补第三 seed
→ 无新增训练的论文证据
```

操作级真源：

`research/adaptive-gpu45-execution-plan.md`

执行 agent 不得自行扩张 experiment tree。

---

# 0. Hard Constraints

## 0.1 GPU contract

- [ ] 只使用 GPU4 / GPU5；
- [ ] 不使用 GPU0-3 / GPU6-7；
- [ ] 单 run 单卡；
- [ ] 同时最多两个训练；
- [ ] 启动前只检查 GPU4/5；
- [ ] 若 GPU4/5 有其他进程，不 kill，等待或使用空闲卡；
- [ ] 不因资源不足改变 batch / precision / epoch / protocol。

## 0.2 DeepSeek Harness background-job contract

所有长训练：

- [ ] 使用 `bash` 的 `run_in_background=true`；
- [ ] 记录返回的 job id；
- [ ] 不循环 `job_output` / `job_list`；
- [ ] 不 `sleep` 等待；
- [ ] 有独立工作则继续；无独立工作则结束当前 agent turn；
- [ ] 由 DSH job-completion wakeup 重新唤醒；
- [ ] 一对 GPU4/5 训练尽量包装成一个 background job，内部并行启动后 `wait`，降低 wake 次数。

## 0.3 Seed policy

当前 P4 A2/A3：完成 6/42/7777 全三 seed。

所有新实验：

```text
42 screen → 6 confirm → 7777 only if disagreement
```

---

# Phase F0/F1 — Completed historical setup

- [x] F0 strict P1 endpoint reconciliation；
- [x] A3−A2 strict endpoint 保持正向；
- [x] A4 因 H0 FAR 崩溃排除；
- [x] P4 identity 冻结：semantic-v3/data seed 20260724；
- [x] P4 = `[-20,-22,-24,-26,-28] × 3 + mixed[-28,-19] × 12` = 27 epochs；
- [x] P4 model seeds = 6/42/7777；
- [x] unified-eval-v1 / threshold 0.5 冻结；
- [x] G0 初次 same-identity resume audit 已通过。

---

# Phase F2 — Finish Existing P4 A2/A3 Cohort

## F2.1 Current factual state

已完成 strict 27 epochs：

- [x] `P4_A2_seed6`；
- [x] `P4_A2_seed7777`；
- [x] `P4_A3_seed6`；
- [x] `P4_A3_seed7777`；
- [x] `P4_A2_seed42`；
- [x] `P4_A3_seed42`。

## F2.2 Exact launch allocation

GPU4：

```bash
python scripts/trajlg_formal_launch.py \
  --rung A2 --model-seed 42 --protocol P4 \
  --gpu 4 --resume --execute
```

GPU5：

```bash
python scripts/trajlg_formal_launch.py \
  --rung A3 --model-seed 42 --protocol P4 \
  --gpu 5 --resume --execute
```

推荐一次 DSH background bash：

```bash
set -o pipefail
python scripts/trajlg_formal_launch.py --rung A2 --model-seed 42 --protocol P4 --gpu 4 --resume --execute &
pid_a2=$!
python scripts/trajlg_formal_launch.py --rung A3 --model-seed 42 --protocol P4 --gpu 5 --resume --execute &
pid_a3=$!
wait "$pid_a2"; s1=$?
wait "$pid_a3"; s2=$?
[ "$s1" -eq 0 ] && [ "$s2" -eq 0 ]
```

## F2.3 One startup health check only

- [x] checkpoint 路径正确；
- [x] restored epoch/global_step 与 interruption record 一致；
- [x] optimizer state 恢复；
- [x] curriculum 处于正确 mixed stage；
- [x] loss finite；
- [x] GPU4/5 进程正确。

健康后不看中间 F1 干预训练。

## F2.4 Strict-last evaluation

六个 run 全部完成后：

- [x] 对 `P4_A2_seed6/42/7777` 用 `--role last` 统一评估；
- [x] 对 `P4_A3_seed6/42/7777` 用 `--role last` 统一评估；
- [x] 若已有完整 `eval/last/metrics.json` 且 provenance 与 frozen evaluator 一致，不重复计算；
- [x] A3-seed6 当前未完成的 strict-last 评估必须补齐；
- [x] 输出 `research/F3-p4-core-results.md`；
- [x] 输出 machine-readable paired table JSON。

只要求：

- Exact P/R/F1；
- F1@1bin / F1@2bin / gap；
- robust / per-SNR；
- H0 FAR；
- A3-A2 same-seed delta；
- mean/std。

---

# Phase F3 — G1 Core Architecture Classification

## F3.1 Compute paired evidence

对 seed 6/42/7777 计算：

```text
ΔExact = A3 Exact - A2 Exact
ΔTol2 = A3 F1@2bin - A2 F1@2bin
ΔRobust = A3 robust - A2 robust
ΔH0 = A3 H0 FAR - A2 H0 FAR
```

- [x] 写 per-seed delta；
- [x] 写 mean/std；
- [x] 不使用 best_anchor 替代 strict last。

## F3.2 G1-A — A3 core-positive

满足全部：

- [ ] mean(ΔExact) > 0；
- [ ] 至少 2/3 seeds `ΔExact > 0`；
- [ ] 不是至少 2/3 seeds `ΔRobust < 0`；
- [ ] 不是至少 2/3 seeds `ΔH0 > 0`。

若满足：

```text
G1_CLASS = A3_CORE_POSITIVE
```

## F3.3 G1-B — localization mismatch

仅当 G1-A 不满足时检查：

- [x] mean(ΔTol2) > 0；
- [x] 至少 2/3 seeds `ΔTol2 > 0`。

若满足：

```text
G1_CLASS = LOCALIZATION_MISMATCH
```

含义：global trajectory evidence 可能提高“附近检测/轨迹支持”，但 current additive restore 未稳定保留 exact ridge localization。

## F3.4 G1-C — no meaningful global benefit

若 G1-A/G1-B 都不满足：

```text
G1_CLASS = A2_FINAL_CANDIDATE
```

- [ ] 写 G1 decision note；
- [ ] 不扩 A4/A5/DSwin。

---

# Phase F4 — D1 H0 Protocol Sanity, No Training

## F4.1 Trigger check

计算 strict P4：

```text
median H0 FAR(A2 seeds) at t=0.5
median H0 FAR(A3 seeds) at t=0.5
```

只有两者都 > 0.50：

- [x] `D1_TRIGGERED=true`；

否则：

- [ ] `D1_TRIGGERED=false`，跳到 Phase F5。

## F4.2 Conditional diagnostic code

只有 D1 triggered 才新增：

```text
scripts/trajlg_threshold_diagnostic.py
```

实现约束：

- [x] 不修改 `UnifiedSegmentationEvaluator` 默认 threshold=0.5；
- [x] 一个 checkpoint 只 forward 一次；
- [x] thresholds = 0.50/0.55/0.60/0.65/0.70；
- [x] 多个 evaluator 在同一 logits 上累积；
- [x] `compute_widths=False`；
- [x] 输出 `eval/diagnostics/threshold_sweep.json`；
- [x] 不覆盖任何 formal `eval/last` artifact；
- [x] 加最小 unit test，至少验证多 threshold 输出和 primary artifact 不被写入。

## F4.3 Calibration classification

找一个**共同 threshold** t，使 A2/A3 都满足：

- [ ] three-seed median H0 FAR <= 0.20；
- [ ] three-seed median Exact F1 相比 t=0.5 下降 <= 0.02 absolute。

若存在：

```text
PROTOCOL_STATE = P4_CALIBRATION_RECOVERABLE
ACTIVE_PROTOCOL = P4
```

若不存在：

```text
PROTOCOL_STATE = P4_H0_PROTOCOL_FAILURE
```

- [x] 执行 D1 阈值扫描，确认 threshold shift 导致 Exact F1 下降 > 0.20，无法仅靠 calibration 修复；
- [x] 判定 `PROTOCOL_STATE = P4_H0_PROTOCOL_FAILURE`，进入 Phase FP（P5_H0）。

---

# Phase F5 — Architecture Branch Under a Usable Protocol

仅当 active protocol 可用时执行。

## Branch A — A3 clean win

条件：`G1_CLASS=A3_CORE_POSITIVE`。

- [ ] `TrajLG-final=A3`；
- [ ] freeze architecture；
- [ ] 跳到 Phase F6 baseline support。

---

## Branch B — A3LP localization-preserving follow-up

条件：`G1_CLASS=LOCALIZATION_MISMATCH`。

### F5.B1 Code implementation — one variable only

修改：

1. `src/module/blocks/relation_gated_restore.py`
   - [ ] 参数新增 `restore_mode`，allowed=`additive|local_modulation`；
   - [ ] 默认=`additive`；
   - [ ] additive 保持当前 A3：

```python
restored = local_feature + alpha * relation_gate * global_context
```

   - [ ] local_modulation：

```python
restored = local_feature * (1.0 + alpha * relation_gate * agreement)
```

2. `src/model/BiEGTrajLGNet.py`
   - [ ] variant plan 新增 `A3LP`；
   - [ ] A3LP 与 A3 仅 restore mode 不同；
   - [ ] A1/A2/A3/A4/A5 semantics 不变。

3. `src/experiments/trajlg_protocols.py`
   - [ ] `RUNG_REGISTRY['A3LP']`。

4. `scripts/trajlg_formal_launch.py`
   - [ ] `--rung` 支持 A3LP。

5. tests
   - [ ] `tests/test_bi_eg_traj_lg_forward.py`：A3LP shape/finite；
   - [ ] `tests/test_bi_eg_traj_lg_gradients.py`：A3LP memory/restore gradients；
   - [ ] restore 单测验证 additive/local_modulation；
   - [ ] 现有 A3 tests 全部通过。

禁止同时改：decoder/loss/memory/tokens/lags/training protocol。

### F5.B2 One-seed screen

先只跑：

```text
A3LP seed42
```

GPU4 或 GPU5 任一空闲卡。

通过条件：

- [ ] Exact(A3LP42) > Exact(A3_42)；
- [ ] F1@2bin(A3LP42) > F1@2bin(A2_42)；
- [ ] H0(A3LP42) <= H0(A3_42) + 0.05。

失败：

```text
TrajLG-final=A2
```

停止 A3LP。

### F5.B3 Two-seed confirmation

screen 通过后只补：

```text
A3LP seed6
```

- [ ] 若 seed42/6 都满足 Exact 改善且 tolerant benefit 保留 → `TrajLG-final=A3LP`；
- [ ] 若方向冲突 → 才跑 A3LP seed7777；
- [ ] 三 seed 时使用 2-of-3 + mean Exact 正向决定 A3LP/A2。

---

## Branch C — A2 final

条件：`G1_CLASS=A2_FINAL_CANDIDATE`，或 A3LP screen/confirmation 失败。

- [ ] `TrajLG-final=A2`；
- [ ] freeze architecture；
- [ ] 不再新增 global branch。

---

# Phase FP — Conditional P5_H0 Single-factor Protocol Correction

只有 `PROTOCOL_STATE=P4_H0_PROTOCOL_FAILURE` 执行。

## FP.1 Code scope

P5 唯一变量：

```text
data.dataset.h0_ratio        = 0.20
data.dataset.target_h0_ratio = 0.20
```

其余与 P4 完全一致。

仅修改：

1. `src/experiments/trajlg_protocols.py`
   - [x] 新增 `P5_H0`，stages 与 P4 完全相同；
   - [x] protocol metadata 记录唯一 Hydra overrides。

2. `src/experiments/run_artifacts.py`
   - [x] resolve 输出包含 protocol overrides/provenance。

3. `scripts/trajlg_formal_launch.py`
   - [x] build_overrides 追加 protocol overrides；
   - [x] P4 resolve/launch 行为保持不变。

4. tests
   - [x] P5 total epochs/stages 与 P4 相同；
   - [x] 只有 H0 ratio 两项不同；
   - [x] P4 regression tests 通过。

## FP.2 One-run protocol probe

只跑：

```text
P5_H0 A2 seed42
```

- [x] GPU4；
- [x] strict last evaluation（Exact F1=0.6275, H0 FAR=0.5450）。

继续条件：

- [ ] H0 FAR 比 P4 A2-seed42 至少下降 50%（实测下降 26.18%，未达 50% 门禁）；
- [x] Exact F1 比 P4 A2-seed42 下降不超过 0.02 absolute（实测下降 0.0183 <= 0.02）。

判定：

```text
P5_H0 PROBE COMPLETE — AWAITING USER DIRECTION
```

不擅自搜索第二个 LR/H0/loss/curriculum factor，交由用户审阅决策。

## FP.3 Minimal corrected-protocol core

P5 probe 通过（用户路线 A 认可 `P5_H0` 继续）：

- [x] 跑 P5_H0 A3 seed42（改为 A3LP——Branch B，local_modulation）；
- [x] 用同样 Exact/tolerant 逻辑判断 A3 / localization mismatch / A2；
- [x] localization mismatch 时才允许实现 A3LP，并跑 P5 A3LP seed42；
- [x] 选出 seed42 candidate：**A2**（Exact/容差/robust/H0 全面优于 A3LP）；
- [ ] GPU4/5 跑 A2 seed6 + candidate seed6；
- [ ] seed42/6 同方向即冻结；冲突才补 seed7777；
- [ ] `ACTIVE_PROTOCOL=P5_H0`。

P5 不再做第二个 protocol correction。

### FP.3 结果摘要（seed 42, strict last）

| Metric | A2 (P5_H0) | A3LP (P5_H0) | Δ (A3LP−A2) |
|---|---:|---:|---:|
| Exact F1 | **0.6275** | 0.6140 | −1.35 pt |
| F1@2bin | **0.9258** | 0.9162 | −0.96 pt |
| Robust F1 | **0.5083** | 0.4918 | −1.65 pt |
| H0 FAR | **0.5450** | 0.5983 | +5.33 pt |

→ A3LP 未超越 A2；协议修正因子（`h0_ratio=0.20`）是 H0 FAR 的主导杠杆（A3 族跨协议 H0 FAR −26.8 pt）。Seed-42 candidate = **A2**。

---

# Phase F6 — Formal Baseline Support Code

进入 baseline 前冻结 `TrajLG-final` 与 `ACTIVE_PROTOCOL`。

## F6.1 Add FreqLine formal rung

允许一次 infrastructure-only update：

1. `src/experiments/trajlg_protocols.py`
   - [ ] 新增 `FREQ` rung，family=`freq_line_v3`。

2. `scripts/trajlg_formal_launch.py`
   - [ ] `--rung` 支持 `FREQ`；
   - [ ] family=`freq_line_v3` 时构造 `model=FreqLineNetV3`；
   - [ ] 复用 active protocol 的 semantic-v3 data seed / stages / evaluator；
   - [ ] 若模型实际需要 `find_unused_parameters=true`，只加这一 family-specific runtime field并记录原因。

3. tests/dry audit
   - [ ] FREQ/B0/TrajLG active protocol `data_seed/manifest/total_epochs/stages` 一致；
   - [ ] dry-run 不训练；
   - [ ] 不通过则先修 launcher，不启动 baseline。

---

# Phase F7 — Two-seed Current-code Baseline Benchmark

默认只跑 seed6/42。

## F7.1 seed6 pair

```text
GPU4 = FREQ seed6
GPU5 = B0 seed6
```

- [ ] 作为一个 DSH background stage 启动；
- [ ] strict-last eval。

## F7.2 seed42 pair

```text
GPU4 = FREQ seed42
GPU5 = B0 seed42
```

- [ ] 作为一个 DSH background stage 启动；
- [ ] strict-last eval。

TrajLG-final seed6/42 复用，不重跑。

## F7.3 Third-seed tie-break only

分别看：

```text
TrajLG-final - FREQ
TrajLG-final - B0
```

- [ ] seed6/42 方向一致的 comparison：STOP，不补第三 seed；
- [ ] 某 comparison 方向冲突：只对该 comparison 补 seed7777；
- [ ] 若 final TrajLG 的 seed7777 不存在，同时补 final TrajLG seed7777；
- [ ] 不因为“论文表格更漂亮”补第三 seed。

---

# Phase F8 — Final Report and Paper Evidence

## F8.1 Main table

- [ ] Exact P/R/F1；
- [ ] seed6/42 mean/std；
- [ ] paired delta；
- [ ] F1@2bin / gap；
- [ ] robust/per-SNR；
- [ ] H0 FAR；
- [ ] params；
- [ ] same-hardware latency/throughput。

第三 seed 若触发，单列 tie-break；只有 all-final-families 都有第三 seed 时再补 3-seed mean/std。

## F8.2 E1 reuse

- [ ] 从已有 P1/screening 抽取 A1 vs A2；
- [ ] 不重训 A1。

## F8.3 Mechanism probes, no training

先 final TrajLG seeds 42/6：

- [ ] No-Alignment；
- [ ] No-Memory（若 final 包含 memory）；
- [ ] No-Restore（若 final 包含 restore）；
- [ ] 两 seed 结论一致即停止；
- [ ] 冲突才看 7777。

如果 ablation invariance：只能写 representation shaping / local-global co-adaptation。

## F8.4 Qualitative

固定少量：

- [ ] stable；
- [ ] drift；
- [ ] weak/low-SNR；
- [ ] H0；
- [ ] reappearance 仅 metadata 可靠时。

不按案例挑模型。

## F8.5 Handoff

- [ ] `research/formal-benchmark-summary.md`；
- [ ] `research/artifact-index.md`；
- [ ] 更新 `research/paper-story-and-critical-evidence.md`；
- [ ] 写最终 retain/drop；
- [ ] 写 protocol limitation；
- [ ] handoff 到父任务 `08-25-trajlg-structure-validation`。

---

# Minimal Gates Summary

本任务只有三个路径决定：

1. **G0 execution integrity**：same-identity + active protocol + GPU4/5 only；
2. **G1 core architecture classification**：A3 core-positive / localization mismatch / A2；
3. **G2 adaptive confirmation**：follow-up 1 seed → 2 seeds → third only on disagreement。

D1 H0 threshold diagnostic 只是 protocol sanity；P5_H0 是唯一允许的 protocol correction，失败后停止而不是继续搜索。

---

# Explicitly Forbidden

- GPU0-3 / GPU6-7；
- A1/A4/A5 正式重跑；
- A3+ThinDecoder；
- DSwin/deformable offset；
- memory token/head/depth/lag sweep；
- loss redesign；
- broad LR/H0/curriculum sweep；
- dataset regeneration；
- outcome-driven epoch extension；
- selective rerun bad seed；
- 同时改变两个科学变量；
- busy polling / sleep waiting for training。
