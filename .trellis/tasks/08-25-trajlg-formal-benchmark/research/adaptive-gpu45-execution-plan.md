# Adaptive GPU4-5 Execution Plan — TrajLG Formal Benchmark

## Purpose

该文档是本任务后续执行的**操作级真源**。目标是在只可使用 **GPU4 / GPU5** 的条件下，以最少必要实验完成：

1. 当前 P4 A2/A3 核心因果实验；
2. 必要的 Exact-vs-tolerant / H0 协议诊断；
3. 按结果进入预先定义的最小分支；
4. 最终 current-code baseline 对比；
5. 论文主张所需的无新增训练证据。

不允许执行 agent 在运行过程中自行扩张 architecture ladder、loss、dataset 或超参数搜索。

---

## 1. Fixed scientific story

本文不是泛化的 Local-Global fusion。核心链路固定为：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Compact Trajectory-level Global Evidence
→ Selective Global-to-Local Calibration
→ Simple Decoder
```

三个科学问题：

- **Q1 — Where did the same line move?** A1 vs A2 已有证据回答 trajectory correspondence 是否必要；不再训练 A1。
- **Q2 — Is aligned local evidence enough?** A2 vs A3 回答轨迹对齐之后 global trajectory evidence 是否仍有价值。
- **Q3 — Does the final route improve the detector family?** 最终 TrajLG 与 FreqLineNetV3-current / BiEGPGLGNetLite-current 比较。

术语边界：当前实现没有独立 global existence head。使用 `trajectory-level existence evidence` / `global trajectory-consistency evidence`，不得写 `global existence prediction`。

---

## 2. Hard compute contract

### Allowed GPUs

只允许：

```text
GPU4
GPU5
```

禁止：GPU0-3、GPU6-7。

### Scheduling

- 每个训练 run 单卡；
- 同时最多两个训练 run：GPU4 一个、GPU5 一个；
- evaluation/diagnostic 可在 GPU4/5 分摊；
- 启动前只检查 GPU4/5 的占用；若其中某卡已有非本任务进程，不杀进程，等待或只使用另一张卡；
- 不因 GPU 资源不足修改 batch、precision、protocol 或 epoch。

### Background execution

长训练必须使用 DeepSeek Harness `bash(..., run_in_background=true)` / job runtime，而不是通过 agent 高频 `job_output` / `sleep` 轮询。

建议把一对 GPU4/5 训练包装成**一个 DSH background job**：shell 内启动两个子进程并 `wait`，这样每个 stage 只产生一次 job-completion wake。

---

## 3. Seed policy

### Current A2/A3 exception

当前 P4 A2/A3 保留 seeds `6 / 42 / 7777`，原因不是“所有实验都必须三 seed”，而是：

1. seed6 与 seed7777 已出现方向不完全一致；
2. seed42 已完成大部分训练，只剩 A2 约 6 轮、A3 约 10 轮；
3. P4 formal cohort 已预先冻结为三个 seeds。

因此当前第三 seed 必须补完。

### All follow-up experiments

统一采用：

```text
1 seed screening
→ 2 seeds confirmation
→ third seed only if the first two disagree
```

默认顺序：`42 → 6 → 7777`。

第三 seed 不是默认动作。

---

# 4. Stage S1 — Finish the existing P4 core cohort

## S1.1 Resume the only incomplete pair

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

使用已有 `last.ckpt` same-identity resume；禁止重头训练。

### One DSH background-job pattern

推荐由 agent 作为一次 background bash 启动：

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

只做一次启动健康检查。之后由 DSH job completion 唤醒 agent，不轮询。

## S1.2 Complete strict-last evaluation

六个正式 checkpoint：

```text
P4_A2_seed6
P4_A2_seed42
P4_A2_seed7777
P4_A3_seed6
P4_A3_seed42
P4_A3_seed7777
```

全部用 `scripts/trajlg_evaluate_checkpoint.py --role last` 和 frozen `unified-eval-v1` 评估。

正式主读数始终是 `last.ckpt`；`best_anchor` 只作为历史/训练动力学参考，不能替代 strict endpoint。

## S1.3 Required compact table

只汇总：

- Exact precision / recall / F1；
- F1@1bin / F1@2bin 与 exact-to-tolerant gap；
- robust / per-SNR F1；
- H0 sample FAR；
- per-seed A3-A2 delta；
- mean/std。

不新增 topology/line-width 等阻塞指标。

---

# 5. G1 — Core architecture classification

G1 是本任务最重要的结构门禁，仅做一次。

定义每个 seed：

```text
ΔExact = Exact_F1(A3) - Exact_F1(A2)
ΔTol2  = F1@2bin(A3) - F1@2bin(A2)
ΔRobust = Robust_F1(A3) - Robust_F1(A2)
ΔH0 = H0_FAR(A3) - H0_FAR(A2)    # negative is better
```

## G1-A — A3 core-positive

若：

1. mean(ΔExact) > 0；
2. 至少 2/3 seeds 的 ΔExact > 0；
3. 不存在系统性代价：不能出现至少 2/3 seeds `ΔRobust < 0`，也不能出现至少 2/3 seeds `ΔH0 > 0`；

则记录：

```text
provisional TrajLG = A3
```

## G1-B — Localization-mismatch signature

若 A3 不满足 G1-A，但：

1. mean(ΔTol2) > 0；
2. 至少 2/3 seeds 的 ΔTol2 > 0；

则记录：

```text
A3 has trajectory/tolerant benefit but exact localization is not preserved
```

进入条件分支 **B — A3-LP**，但先完成 H0 protocol sanity。

## G1-C — No meaningful global benefit

若既不满足 G1-A，也不满足 G1-B：

```text
provisional TrajLG = A2
```

不再新增 global-branch architecture。

注意：G1 不因为单个 seed 波动扩张 A4/A5/DSwin。

---

# 6. D1 — Necessary H0 protocol sanity (no training)

该步骤不是新的性能门禁，只用于判断 P4 是否可以继续作为最终 benchmark protocol。

## Trigger

仅当以下条件成立才运行 threshold diagnostic：

```text
median H0 FAR(A2, threshold=0.5) > 0.50
AND
median H0 FAR(A3, threshold=0.5) > 0.50
```

若不成立，跳过 D1，直接进入第 7 节的 architecture branch。

## Diagnostic implementation

新增独立脚本：

```text
scripts/trajlg_threshold_diagnostic.py
```

要求：

- 不修改 `UnifiedSegmentationEvaluator` 的默认 threshold=0.5 语义；
- 同一 checkpoint 只做一次 forward；
- 同一输出并行累积 thresholds：`0.50 / 0.55 / 0.60 / 0.65 / 0.70`；
- `compute_widths=False`；
- 输出到 `<run>/eval/diagnostics/threshold_sweep.json`；
- 记录 Exact F1、F1@2bin、H0 FAR、H0 max/top-k probability；
- 不覆盖 `eval/last/` 或 `eval/best_anchor/`。

## Calibration-recoverable classification

若存在**一个共同 threshold** `t ∈ {0.55,0.60,0.65,0.70}`，使 A2 与 A3 都满足：

- three-seed median H0 FAR <= 0.20；
- 相对 threshold=0.5 的 three-seed median Exact F1 下降 <= 0.02 absolute；

则记录：

```text
P4 H0 issue = calibration-dominant / recoverable
```

P4 保持 active protocol；论文 primary 仍报告 frozen threshold=0.5，threshold diagnostic 只作为 operating-point 辅助分析。

若不存在这样的共同 threshold，则记录：

```text
P4 H0 issue = protocol/training-level, not merely threshold calibration
```

进入 **Branch P — P5_H0 single-factor correction**。

---

# 7. Architecture branches when P4 remains usable

## Branch A — A3 wins cleanly

条件：G1-A 且 D1 未触发 protocol failure。

动作：

```text
TrajLG-final = A3
```

不改模型，直接进入 final baseline。

---

## Branch B — A3-LP localization-preserving follow-up

只有 G1-B 才允许进入。

### Scientific question

当前 A3 的 global context 通过 additive residual 进入 L3。如果 tolerant 变好而 Exact 不升，唯一允许回答的问题是：

> 能否让 global trajectory evidence **调节** local ridge evidence，而不把 coarse global feature 直接加到局部空间表征中？

### Only allowed architecture change

新增 variant：

```text
A3LP
```

语义：与 A3 完全相同，只把 Restore-L3 的融合方式从 additive global residual 改成 localization-preserving local modulation。

当前 A3：

```python
restored = local_feature + alpha * relation_gate * global_context
```

A3LP：

```python
restored = local_feature * (1.0 + alpha * relation_gate * agreement)
```

其中 `agreement` 使用现有 local-global cosine agreement，范围约 [-1, 1]，broadcast 到 channel；因此 global evidence 只能有界增强/抑制已有 local representation，不直接注入新的 coarse spatial feature。

### Exact code scope

只有触发 Branch B 后才允许修改：

1. `src/module/blocks/relation_gated_restore.py`
   - 新增 `restore_mode='additive'|'local_modulation'`；
   - 默认 `additive`，保证 A3 语义不变；
   - `local_modulation` 使用上式；
   - 现有 gate / agreement / alpha / diagnostics 保留。

2. `src/model/BiEGTrajLGNet.py`
   - `_TRAJLG_VARIANT_PLANS` 新增 `A3LP`；
   - A3LP = A3 的 correlation/mixer/memory/Restore-L3/plain decoder，只改变 restore mode；
   - 现有 A1-A5 行为不得变化。

3. `src/experiments/trajlg_protocols.py`
   - `RUNG_REGISTRY` 新增 `A3LP`。

4. `scripts/trajlg_formal_launch.py`
   - `--rung` choices 新增 `A3LP`。

5. tests
   - 扩展 `tests/test_bi_eg_traj_lg_forward.py`：A3 与 A3LP shape/finite；
   - 扩展 `tests/test_bi_eg_traj_lg_gradients.py`：A3LP memory/restore 参数有梯度；
   - 新增/扩展 restore 单测：`restore_mode=additive` 与 `local_modulation` 都可前向，A3 默认结果路径不变。

禁止同时改 decoder、loss、memory token、lags、protocol。

### Adaptive seed execution

1. **screen:** A3LP seed42，仅 GPU4；
2. 通过后 **confirm:** A3LP seed6，仅 GPU4 或 GPU5；
3. 只有 seed42 与 seed6 的结论方向冲突，才补 A3LP seed7777。

A2/A3 同 seed 结果全部复用，不重跑。

### A3LP screen condition

相对同 seed 的 A3/A2，必须同时满足：

- Exact F1(A3LP) > Exact F1(A3)；
- F1@2bin(A3LP) > F1@2bin(A2)，即不丢掉触发 Branch B 的 tolerant benefit；
- H0 FAR(A3LP) 不比 A3 恶化超过 0.05 absolute。

未通过：立即停止 A3LP，`TrajLG-final=A2`。

两个 seeds 均同方向通过：`TrajLG-final=A3LP`。

两 seed 冲突：补 seed7777，以 2-of-3 + mean Exact 正向决定 A3LP 或 A2。

---

## Branch C — A2 final

条件：G1-C，或 Branch B 的 A3LP 未通过。

动作：

```text
TrajLG-final = A2
```

论文故事收敛为：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Simple Decoder
```

不再救 global branch。

---

# 8. Branch P — P5_H0 single-factor protocol correction

只有 D1 判定 P4 H0 不是简单 threshold calibration 时才进入。

P4 结果完整保留，不覆盖、不改名。

## P5 only allowed change

只增加 H0 negative exposure：

```text
data.dataset.h0_ratio:        0.10 → 0.20
data.dataset.target_h0_ratio: 0.10 → 0.20
```

其余保持 P4 完全一致：SNR curriculum、27 epochs、optimizer、LR、data seed、model seed、architecture、evaluator 全不变。

### Conditional code scope

触发 Branch P 后才修改：

1. `src/experiments/trajlg_protocols.py`
   - 新增 `P5_H0`，stages 与 P4 完全相同；
   - seeds 仍允许 `6/42/7777`；
   - 在 protocol metadata 中记录唯一 Hydra overrides：
     - `data.dataset.h0_ratio=0.20`
     - `data.dataset.target_h0_ratio=0.20`

2. `src/experiments/run_artifacts.py`
   - `resolve_run_config()` 将 protocol-level hydra overrides 写入 run_config/provenance。

3. `scripts/trajlg_formal_launch.py`
   - `build_overrides()` 追加 frozen protocol overrides；
   - P4 无 overrides，行为必须 bit-for-bit 语义不变。

4. tests
   - 扩展 protocol tests：P5_H0 stages/epochs 与 P4 相同，只允许 H0 ratio 两项不同；
   - P4 resolve 输出保持不变。

## P5 adaptive execution

### P5-1 protocol probe

只训练：

```text
A2 seed42
```

若相比 P4 A2 seed42：

- H0 FAR 没有至少下降 50%；或
- Exact F1 下降 > 0.02 absolute；

则 **STOP**：记录 `P5_H0 failed`，不再搜索第二个 protocol factor，交回人工重新规划。

### P5-2 core comparison

若 P5-1 通过：

1. 训练 A3 seed42；
2. 依据与 G1 相同的 Exact/tolerant逻辑判断 A3 / localization mismatch / A2；
3. 若出现 localization mismatch，允许按 Branch B 实现并训练 A3LP seed42；
4. 对最终候选与 A2 再跑 seed6 pair；
5. seed42 与 seed6 方向一致即停止；冲突才补 seed7777。

P5 下不再做第二轮 protocol sweep。

---

# 9. Final current-code baseline benchmark

使用 active protocol：

- P4，如果 D1 未触发 Branch P；
- P5_H0，如果 Branch P 通过。

## Required baseline support code

在进入 baseline phase 前，允许一次纯 infrastructure update，使同一个 formal launcher 能构造 FreqLine current model：

1. `src/experiments/trajlg_protocols.py`
   - 新增 baseline rung `FREQ`：family=`freq_line_v3`；

2. `scripts/trajlg_formal_launch.py`
   - `--rung` choices 新增 `FREQ`；
   - `build_overrides()` 对 `freq_line_v3` 只切换 model construction 为 `model=FreqLineNetV3`，保持 active protocol 的 semantic-v3 data / curriculum；
   - 若 FreqLine 构造确实需要 `find_unused_parameters=true`，只添加该 family-specific construction/runtime 必需项，并在 research note 记录；不得改训练难度。

`B0` 继续表示 `BiEGPGLGNetLite-current`。

在正式启动前必须 dry-resolve 证明 FREQ/B0 与 TrajLG 的 data seed、manifest、curriculum、max_epochs、evaluator identity 一致。

## Seed plan

默认正式比较只新增：

```text
seed6:
  GPU4 = FREQ
  GPU5 = B0

seed42:
  GPU4 = FREQ
  GPU5 = B0
```

TrajLG-final 的 seed6/42 直接复用。

### Third-seed rule

比较 `TrajLG-final - FREQ` 和 `TrajLG-final - B0` 的 paired Exact F1：

- 两个 seeds 对某个 comparison 的方向一致 → 不补第三 seed；
- seed6/42 对某个 comparison 方向相反 → 只对该冲突 comparison 补 seed7777；
- 若 TrajLG-final seed7777 不存在，则同时补对应 TrajLG-final seed7777。

第三 seed 是 tie-break evidence，不是默认主表要求。

## Final table

主表报告：

- Exact P/R/F1；
- seed6/42 mean/std；
- paired delta；
- F1@2bin / gap；
- robust/per-SNR；
- H0 FAR；
- params / same-hardware latency or throughput。

若触发 third seed，单独报告 tie-break，并可在所有 final families 都有第三 seed 时再给 3-seed mean/std。

---

# 10. Paper evidence after training — no new training

只保留必要证据：

1. **E1 A1 vs A2**：复用已有 screening/strict endpoint；
2. **Core causal result**：A2 vs final global candidate（若 final=A2，则诚实报告 global branch 未通过）；
3. **Mechanism probe**：final TrajLG 先跑 seeds 42/6 的 No-Alignment / No-Memory / No-Restore；两 seed 结论一致即停止，冲突才看 7777；
4. **Qualitative**：固定少量 stable / drift / weak / H0 案例；metadata 不可靠则不做 reappearance 专项；
5. **Efficiency**：统一 GPU4 或 GPU5 测量，不混不同硬件结果。

不新增训练。

---

# 11. Minimal gates summary

只保留三个真正改变执行路径的决策：

### G0 — Execution integrity

same-identity / active protocol / GPU4-5 only。属于执行检查，不是性能门禁。

### G1 — Core architecture classification

A3 core-positive / localization-mismatch / no-global-benefit。

### G2 — Adaptive confirmation

所有 follow-up 使用 `1 → 2 → 3 only on disagreement`；两 seed 同方向即停止，第三 seed 只解决冲突。

H0 threshold diagnostic 是 protocol sanity，不单列新的性能 gate；只有明确 protocol-level failure 才进入唯一 P5_H0 修正。

---

# 12. Explicitly forbidden

除非用户另开任务，禁止：

- 使用 GPU0-3 或 GPU6-7；
- A1/A4/A5 正式重跑；
- DSwin / deformable sampling；
- ThinDecoder rescue；
- memory token/head/depth/lag sweep；
- loss redesign；
- broad LR / H0 ratio / curriculum sweep；
- dataset regeneration；
- outcome-driven epoch extension；
- 因某个 seed 表现差而选择性重跑；
- 同时改两个以上科学变量；
- agent 高频轮询后台训练。

---

# 13. Required artifacts / Trellis updates

每个 stage 完成后：

- 更新 `implement.md` 对应 checkbox；
- 新事实写入 `research/` phase note；
- 保存 exact command / run dir / checkpoint / git commit / metrics / incident；
- observation / interpretation / paper claim 分开写；
- 小步 coherent commit 到 `exp`；
- 不提交 checkpoint、大日志或被仓库策略排除的 runtime artifact。

最终写：

```text
research/formal-benchmark-summary.md
research/artifact-index.md
```

并更新 `paper-story-and-critical-evidence.md`。
