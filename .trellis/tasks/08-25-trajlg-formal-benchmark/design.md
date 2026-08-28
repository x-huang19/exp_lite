# Design — TrajLG Formal Benchmark, Adaptive Evidence Plan and Final Model Selection

## 1. Scientific thesis

本任务不把 TrajLG 叙述成泛化的“Local-Global fusion network”，也不把 memory / attention / SSM 本身作为创新点。

线谱检测包含两类职责不同的证据：

- **Local ridge evidence** 回答“线在哪里”：保留窄带、细长、精确频率位置，但低 SNR、漂移和短时衰落会让局部观测变弱或消失；
- **Trajectory-level global evidence** 回答“这些局部响应能否被同一条持续线谱轨迹解释”：真实线谱跨时间具有持续性、缓慢漂移和短时缺失后的重现，而随机噪声峰缺乏稳定长程一致性。

核心命题：

> **Local evidence tells where the line is; trajectory-level global evidence tells whether that local evidence is supported by a persistent line.**

当前实现没有独立 global existence classifier/head。允许使用 `trajectory-level existence evidence` / `global trajectory-consistency evidence`，不得写成显式 `global existence prediction`。

主链：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Compact Trajectory-level Global Evidence
→ Selective Global-to-Local Calibration
→ Simple Decoder
```

## 2. Three scientific questions only

### Q1 — Why explicit trajectory correspondence?

复用已有 A1 vs A2：固定 frequency-bin 的 temporal modeling 是否足以处理频率漂移？

不再训练 A1。

### Q2 — Is aligned local evidence enough?

A2：

```text
Local ridge evidence → L3 trajectory alignment → plain decoder
```

A3：

```text
Local ridge evidence → L3 trajectory alignment
→ compact trajectory memory → Restore-L3 → plain decoder
```

A2 vs A3 是当前唯一必须补完的内部正式结构实验。

### Q3 — Does the final route improve the current detector family?

最终 TrajLG 与：

- `FreqLineNetV3-current`；
- `BiEGPGLGNetLite-current`；

在同一 active protocol 下比较。

## 3. Why L3

轨迹推理应发生在：

> **the coarsest scale where trajectory geometry remains observable, rather than automatically at the deepest semantic scale.**

输入约 1 Hz/bin；L5 约 8 Hz/cell，2–5 Hz 漂移不足一个 cell。L3 仍能表示跨频率漂移和短时缺失，同时足够紧凑，可进行长程聚合。

因此不默认把 global reasoning 放回 L5，也不默认向 L2/L1 继续恢复。

## 4. Current evidence and why the plan is adaptive

P1 strict endpoint 已显示：

- A2−A1 Exact 方向保持正向；
- A3−A2 Exact 方向保持正向；
- A4 虽 strict Exact 反超，但 H0 FAR 严重崩溃，因此排除。

P4 当前已有 4/6 runs 完成严格 27 epochs；A2/A3 seed42 仍分别保留约 21/17 epoch 的 same-identity checkpoint，可继续完成。已完成 seed6/7777 的 A2/A3 结果对 A3 的方向并不完全一致，并出现“tolerant 较好但 Exact 不一定更好”和 P4 H0 FAR 大幅上升的信号。

因此后续不能机械地“补完 → 立刻跑 6 个 baseline”，而应：

```text
补完当前 formal cohort
→ 一次核心结构判定
→ 仅做必要的 no-training Exact/H0 诊断
→ 按预先定义的最小分支继续
```

完整操作级决策树见：

`research/adaptive-gpu45-execution-plan.md`

## 5. Hard compute contract

仅允许 GPU4 / GPU5：

- 一 run 一卡；
- 同时最多两个训练；
- 不使用 GPU0-3 / GPU6-7；
- 不杀其他用户进程；
- GPU 资源不足不能成为改 batch/protocol/epoch 的理由。

长任务通过 DeepSeek Harness background jobs 运行，由 job-completion wakeup 恢复 agent，不允许持续 polling。

## 6. Seed policy

### Current A2/A3

仍完成 seeds `6/42/7777`，因为：

1. 已有两个完成 seed 方向不完全一致；
2. seed42 已训练大半；
3. P4 formal cohort 已冻结为三 seed。

### Follow-up

统一采用：

```text
seed42 screening
→ seed6 confirmation
→ seed7777 only if the first two disagree
```

不再默认三 seed everywhere。

## 7. Critical evidence and branches

### E1 — A1 vs A2

复用已有证据，不新增训练。

支持：trajectory correspondence/alignment 必要性。

### E2 — A2 vs A3

补完 P4 三 seed，strict `last.ckpt` 为正式终点。

支持：trajectory-level global evidence 是否值得保留。

### D1 — Exact/tolerant + H0 protocol sanity

不新增训练。

- Exact vs F1@1/2bin 用于判断 global trajectory evidence 是否“找到附近但损伤精确 ridge localization”；
- 只有 A2、A3 的 median H0 FAR 都 > 0.5 时才运行 threshold diagnostic；
- threshold diagnostic 只做 `0.50/0.55/0.60/0.65/0.70`，不改变 frozen primary evaluator。

### Branch A — A3 clean win

若 A3 three-seed Exact 总体正向，且没有系统性 robust/H0 代价：

`TrajLG-final=A3`，不改模型。

### Branch B — localization mismatch

若 A3 不满足 clean win，但 F1@2bin 在 three-seed 上总体正向，则只允许一个针对性 follow-up：

`A3LP` = A3 的 localization-preserving restore。

唯一结构改变：

```python
# A3
restored = local_feature + alpha * relation_gate * global_context

# A3LP
restored = local_feature * (1.0 + alpha * relation_gate * agreement)
```

global evidence 只调节已有 local representation，不直接注入 coarse spatial feature。

A3LP 按 `42 → 6 → 7777 only on disagreement`。

### Branch C — no global benefit

若 Exact 与 tolerant 都不支持 A3：

`TrajLG-final=A2`，不继续救 global branch。

### Branch P — protocol-level H0 failure

仅当 threshold diagnostic 不能合理恢复 H0 时进入。

只允许一个 protocol correction：

```text
P5_H0:
h0_ratio        0.10 → 0.20
target_h0_ratio 0.10 → 0.20
```

P5 其余全部继承 P4。先 A2 seed42 单 run probe；若不能明显改善 H0 且保持 Exact，则停止，不继续搜索第二个 protocol factor。

## 8. Minimal gates

本任务只保留三个会改变执行路径的决定：

### G0 — Execution integrity

same-identity、active protocol、GPU4/5 only。不是性能门禁。

### G1 — Core architecture classification

把 P4 结果分类为：

- A3 core-positive；
- localization mismatch；
- no meaningful global benefit。

具体自动判定规则见 `research/adaptive-gpu45-execution-plan.md`。

### G2 — Adaptive confirmation

所有 follow-up 使用 `1 → 2 → third only on disagreement`。两 seed 同方向即停止。

H0 threshold diagnostic 是 protocol sanity，不再单独扩张为多个性能 gate。

## 9. Final baseline design

默认只新增 2 seeds：

```text
seed6:  GPU4 FreqLine / GPU5 B0
seed42: GPU4 FreqLine / GPU5 B0
```

TrajLG-final 复用对应 seed。

只有某个 paired comparison 在 seed6 与 seed42 上方向冲突，才补该 comparison 的 seed7777。

最终模型比较不再默认 3 seeds × 全模型。

## 10. Code-change boundaries

### Before current P4 completes

禁止改：

- `src/model/**`；
- `src/module/blocks/**`；
- loss / dataset generation / curriculum semantics / optimizer。

只允许不改变结果语义的 launcher/path/artifact evaluator infrastructure fix。

### Diagnostic branch

只新增独立 `scripts/trajlg_threshold_diagnostic.py`，不得修改 `unified-eval-v1` primary 定义或覆盖正式 eval artifacts。

### A3LP branch

只允许修改：

- `src/module/blocks/relation_gated_restore.py`；
- `src/model/BiEGTrajLGNet.py`；
- `src/experiments/trajlg_protocols.py`；
- `scripts/trajlg_formal_launch.py`；
- 对应 TrajLG tests。

不得同时改 decoder/loss/memory/lag/protocol。

### P5_H0 branch

只允许 protocol metadata / launcher 支持 `h0_ratio=0.20` 与 `target_h0_ratio=0.20`；P4 行为不得改变。

### Baseline support

只允许把 `FreqLineNetV3-current` 接入 formal launcher，使其复用 active protocol 的 semantic-v3 data/curriculum/evaluator；family-specific 必需构造项必须单独记录。

## 11. Paper-facing result discipline

- 若 A3 胜出：保留 Local → Trajectory → Global → selective local calibration 主线；
- 若 A3LP 胜出：强调“global trajectory evidence 应调节 local evidence，而不是直接写入粗粒度空间内容”；
- 若 A2 胜出：故事收敛到 Local Ridge Evidence + Trajectory Correspondence；
- 若 P4 protocol failure：完整保留 P4 失败证据，不静默修改协议；P5 必须单独命名。

不得为了保住预设故事继续增加 A4/A5/DSwin/loss search。

## 12. Explicitly out of scope

- A1/A4/A5 正式重跑；
- DSwin / deformable fractional sampling；
- ThinDecoder rescue；
- memory token/head/depth/lag sweep；
- loss redesign；
- broad LR/H0/curriculum sweep；
- dataset regeneration；
- outcome-driven epoch extension；
- 高频轮询后台训练。
