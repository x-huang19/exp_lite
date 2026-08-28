# TrajLG Formal Benchmark and Adaptive Final Model Selection

## Goal

在只允许使用 **GPU4 / GPU5**、不继续扩张架构搜索的前提下，完成最终 TrajLG 建模路线选择，并与当前 `FreqLineNetV3`、`BiEGPGLGNetLite` 在同一 active protocol 下比较。

本任务只做真正必要的实验：

1. 复用 A1→A2 既有证据，说明 trajectory correspondence/alignment 的必要性；
2. 补完当前 P4 A2 vs A3 formal cohort，决定 trajectory-level global evidence 是否值得保留；
3. 只做一次 no-training 的 Exact/tolerant + H0 protocol sanity；
4. 根据预先定义的结果分支，最多进入一个 localization-preserving variant 或一个 single-factor protocol correction；
5. 最终 baseline 默认只做 2 seeds，第三 seed 只在 paired ranking 冲突时追加。

不把本任务变成新的架构 ladder、loss search、dataset search 或超参数 sweep。

---

## Scientific Narrative

核心不是 generic Local-Global fusion，而是线谱证据职责分解：

- **Local ridge evidence**：回答“线在哪里”；
- **Trajectory correspondence**：回答“同一条线跨时间/频率移动到哪里”；
- **Trajectory-level global evidence**：回答“这些局部响应是否得到一条持续轨迹支持”；
- **Selective global-to-local calibration**：global evidence 只校准 local evidence，不应粗粒度地直接重画窄线。

主链：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Compact Trajectory-level Global Evidence
→ Selective Global-to-Local Calibration
→ Simple Decoder
```

当前实现没有独立 global existence classifier/head。允许写 `trajectory-level existence evidence` / `global trajectory-consistency evidence`，不得写 `global existence prediction`。

---

## Core Scientific Questions

### Q1 — 仅扩大 temporal receptive field 是否足够？

复用 A1 vs A2，不新增 A1 训练。

### Q2 — 轨迹对齐后还需不需要 global trajectory evidence？

当前必须补完的正式因果实验：A2 vs A3。

### Q3 — 最终建模路线是否优于当前 detector family？

最终 TrajLG 与 current FreqLine/BiEG 比较。

---

## Current State

- F0 strict endpoint 已完成：A3−A2 保持正向；A4 strict Exact 虽反转但 H0 FAR 崩溃，已排除；
- P4 protocol 已冻结：27 epochs，data seed `20260724`，model seeds `6/42/7777`；
- A2/A3 共 6 runs 中已有 4 runs 完成严格 27 epochs；
- `P4_A2_seed42` 已完成约 21 epochs，`P4_A3_seed42` 已完成约 17 epochs，均保留可恢复 `last.ckpt`；
- seed6/7777 已完成结果对 A3 方向不完全一致，同时出现 tolerant-vs-Exact 与 H0 漂移信号；
- 当前下一步不是增加模型，而是只在 GPU4/5 补完 seed42 pair，并完成 strict-last formal table。

完整执行真源：

`research/adaptive-gpu45-execution-plan.md`

---

## Hard Resource Constraint

只允许：

```text
GPU4
GPU5
```

- 单 run 单卡；
- 同时最多 2 个训练；
- 不使用 GPU0-3 / GPU6-7；
- 不终止非本任务进程；
- GPU 不可用时等待，不修改实验身份。

长训练通过 DeepSeek Harness background job 执行；完成通知唤醒 agent，禁止 busy polling。

---

## Seed Policy

### Current core

A2/A3 继续完成 seeds `6/42/7777`，因为 seed42 已训练大半且两个已完成 seed 的方向不完全一致。

### Follow-up and final benchmark

统一：

```text
seed42 screen
→ seed6 confirm
→ seed7777 only if first two disagree
```

最终 baseline 默认只做 seed6/42。

---

## Required Stages

### S1 — Finish P4 core

- same-identity resume A2-seed42 on GPU4；
- same-identity resume A3-seed42 on GPU5；
- 六个 A2/A3 run 全部 strict-last 统一评估；
- 输出 Exact、F1@1/2bin、robust/per-SNR、H0 FAR、paired delta、mean/std。

### G1 — Core architecture classification

将结果分类为：

1. **A3 core-positive**：three-seed Exact 总体正向且无系统性 robust/H0 代价；
2. **localization mismatch**：A3 Exact 不稳定，但 F1@2bin three-seed 总体正向；
3. **no meaningful global benefit**：Exact/tolerant 都不支持 A3。

具体可执行规则见 `research/adaptive-gpu45-execution-plan.md`。

### D1 — H0 protocol sanity, no training

只有 A2 与 A3 的 three-seed median H0 FAR 都 >0.5 时才运行 threshold diagnostic。

阈值仅：`0.50/0.55/0.60/0.65/0.70`。

若一个共同 threshold 能把 A2/A3 median H0 FAR 都压到 <=0.20，同时 Exact median 相对 0.5 下降 <=0.02 absolute，则将问题记录为 calibration-dominant，P4 保持 active。

否则进入唯一 protocol correction：`P5_H0`。

---

## Result-dependent branches

### Branch A — A3 clean win

`TrajLG-final=A3`，不改模型，进入 baseline。

### Branch B — localization-preserving A3LP

只有 G1 判断为 localization mismatch 才允许。

A3LP 只改变 Restore-L3 fusion：

```python
# A3 additive restore
restored = local_feature + alpha * relation_gate * global_context

# A3LP localization-preserving modulation
restored = local_feature * (1.0 + alpha * relation_gate * agreement)
```

A3LP 默认只跑 seed42；通过才跑 seed6；两 seed 冲突才补 seed7777。

不得同时改 decoder/loss/memory/lag/protocol。

### Branch C — A2 final

若 global evidence 没有 meaningful benefit，或 A3LP screen 失败：

`TrajLG-final=A2`。

不继续救 global branch。

### Branch P — P5_H0

只有 P4 H0 被判定为 protocol/training-level failure 才允许。

唯一改变：

```text
h0_ratio        0.10 → 0.20
target_h0_ratio 0.10 → 0.20
```

其余 P4 identity 全部不变。

先跑 A2 seed42。若 H0 FAR 没有至少下降 50%，或 Exact 比 P4 A2-seed42 下降 >0.02 absolute，则停止 P5，不搜索第二个 protocol factor。

若通过，再按 `42 → 6 → 7777 only on disagreement` 完成 A2 / A3 / 条件 A3LP 的最小确认。

---

## Final Current-code Benchmark

active protocol：

- 默认 P4；
- Branch P 通过时改为 P5_H0。

默认新增训练：

| seed | GPU4 | GPU5 |
|---|---|---|
| 6 | FreqLineNetV3-current | BiEGPGLGNetLite-current |
| 42 | FreqLineNetV3-current | BiEGPGLGNetLite-current |

TrajLG-final 复用对应 seed。

只有 `TrajLG-vs-FreqLine` 或 `TrajLG-vs-B0` 在 seed6/42 上方向冲突时，才对该 comparison 补 seed7777。

---

## Formal Metrics

主表只保留：

- Exact precision / recall / F1；
- seed6/42 mean/std；
- paired delta；
- F1@2bin / exact-to-tolerant gap；
- robust/per-SNR；
- H0 FAR；
- params；
- unified GPU4/5 latency/throughput。

第三 seed 若触发，作为 tie-break evidence；只有所有 final family 都有第三 seed 时才重新给 3-seed mean/std。

---

## Code-change Scope

### Current P4 completion

禁止改 model/module/loss/data/curriculum/optimizer。只允许不改变实验语义的 infrastructure fix。

### D1

只新增 `scripts/trajlg_threshold_diagnostic.py`，不得改变 `unified-eval-v1` primary 结果。

### A3LP, only if Branch B

允许：

- `src/module/blocks/relation_gated_restore.py`；
- `src/model/BiEGTrajLGNet.py`；
- `src/experiments/trajlg_protocols.py`；
- `scripts/trajlg_formal_launch.py`；
- 对应 tests。

### P5_H0, only if Branch P

允许 protocol registry / run config / launcher 增加 frozen H0 ratio overrides；P4 必须保持原行为。

### Baseline support

允许把 `FreqLineNetV3-current` 接入 formal launcher，以复用 active protocol 的 semantic-v3 data/curriculum/evaluator；只允许 family-specific 必需构造字段。

---

## Minimal Gates

只有：

1. **G0 execution integrity**：same-identity + GPU4/5 only；
2. **G1 architecture classification**：A3 / localization mismatch / A2；
3. **G2 adaptive confirmation**：1 seed → 2 seeds → third only on disagreement。

D1 是 protocol sanity，不再扩张为额外性能 gate。

---

## Acceptance Criteria

- [x] F0 strict endpoint 与 P4 identity 已冻结；
- [x] A2/A3 4/6 runs 已完成 strict 27 epochs；
- [ ] A2/A3 seed42 在 GPU4/5 same-identity resume 并完成；
- [ ] 六个 strict-last metrics 与 G1 classification 完成；
- [ ] 只有在触发条件成立时完成 D1 threshold diagnostic；
- [ ] 按 Branch A/B/C/P 中唯一适用分支完成 final TrajLG；
- [ ] follow-up 遵守 `1→2→3 only on disagreement`；
- [ ] FreqLine/B0 seed6/42 current-code benchmark 完成；
- [ ] 只有 paired ranking 冲突时追加第三 seed；
- [ ] final model table、mechanism claim、qualitative cases、artifact index 完成；
- [ ] 论文叙事与实际结果一致，不为了保留 A3 预设故事扩实验。

---

## Out of Scope

- GPU0-3 / GPU6-7；
- A1/A4/A5 多 seed 重跑；
- DSwin / deformable sampling；
- ThinDecoder rescue；
- memory/head/depth/lag sweep；
- loss redesign；
- broad LR/H0/curriculum sweep；
- dataset regeneration；
- outcome-driven epoch extension；
- 高频轮询后台训练。

## Blocking Open Questions

None for the current path. 下一执行点固定为：**GPU4=A2-seed42 resume，GPU5=A3-seed42 resume；完成后由 formal results 自动进入预定义分支。**
