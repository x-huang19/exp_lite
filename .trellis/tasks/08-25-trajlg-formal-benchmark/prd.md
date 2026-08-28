# TrajLG Formal Benchmark and Final Model Selection

## Goal

在不继续扩张模型阶梯的前提下，完成最终 TrajLG 结构选择，并把它与当前 `FreqLineNetV3`、`BiEGPGLGNetLite` 放在同一正式协议下比较。

本任务只做三件真正必要的事：

1. 复用已有 A1→A2 证据，说明 **trajectory correspondence/alignment** 相比单纯 L3 temporal modeling 的必要性；
2. 用多种子正式 P4 课程确认 **A2 vs A3**，决定 trajectory-level global evidence + Restore-L3 是否值得保留；
3. 用同一协议训练当前两个 baseline，形成最终三模型对比。

不把本任务变成新的架构搜索、大规模消融或超参数 sweep。

## Scientific Narrative

本文不以泛化的“Local-Global fusion”为主要创新叙事。核心问题来自线谱本身的结构：

- **Local ridge evidence** 提供窄带、细长、精确频率位置的观测，回答“线在哪里”；
- 低 SNR、频率漂移和短时衰落会使局部证据变弱、断裂或消失；
- 真实线谱区别于随机噪声峰的重要信息是跨时间、跨相邻频率形成的持续轨迹一致性；
- 因此 **trajectory-level global evidence** 用于判断一组局部响应是否得到同一条持续线谱轨迹的支持；
- 全局表征较粗，不直接画线，而是通过 relation-gated Restore-L3 有条件地校准局部表示。

核心链路固定为：

```text
Local Ridge Localization
→ Trajectory Correspondence
→ Compact Trajectory-level Global Evidence
→ Relation-Gated Local Restoration
→ Simple Segmentation Readout
```

术语约束：当前实现没有独立 global existence classifier/head。允许使用 `trajectory-level existence evidence` 或 `global trajectory-consistency evidence`，不得写成显式 `global existence prediction`。

## Core Scientific Questions

正式阶段只回答三个问题：

### Q1. 仅扩大时间感受野是否足够？

已有 A1 vs A2 结果用于回答：固定 frequency-bin temporal modeling 是否能够替代显式跨时间/跨频率 trajectory correspondence。

这项证据只复用，不新增 A1 三种子训练。

### Q2. 轨迹对齐后，是否仍需要全局轨迹证据？

A2：

`Local ridge evidence -> L3 trajectory alignment -> plain decoder`

A3：

`Local ridge evidence -> L3 trajectory alignment -> compact trajectory memory -> Restore-L3 -> plain decoder`

A3 相对 A2 只增加 trajectory-level global abstraction + minimal global-to-local restore，因此三种子 `A3-A2` 是本文最关键的结构因果证据。

### Q3. 最终建模路线是否优于当前 detector family？

最终 `TrajLG-final` 与当前代码的：

- `FreqLineNetV3-current`；
- `BiEGPGLGNetLite-current`；

在相同 P4 cohort 下比较。

## Why L3

轨迹推理不默认放在最深语义层，而应放在 **trajectory geometry 仍可辨识的最低分辨率尺度**。

当前输入约 1 Hz/bin；L5 约 8 Hz/cell，2–5 Hz 漂移不足一个 cell，短中断也被显著压缩。L3 仍能感知跨频率漂移和短时缺失，同时已经具有足够压缩率用于长程聚合。

因此本任务不再探索“把所有 global reasoning 移回 L5”或“默认向 L2/L1 全部恢复”的新分支。

## Dependency and Current State

- `08-25-trajlg-structure-screening` 已提供结构筛查与 handoff；
- F0 严格 last-checkpoint 复核后，A3 相比 A2 保持正向；A4 虽 Exact 反转，但 H0 FAR 严重恶化，故不进入正式 cohort；
- A2/A3 三个 seeds 共六个 P4 runs 已发射，后因用户指令在 epoch 13/16 中断；
- 六个 `last.ckpt`、optimizer/curriculum state 与 provenance 已保留；
- 下一步采用 **same-identity resume**，补齐严格 27 epochs。

## Formal Cohort Identity

正式运行共用：

- semantic-v3 data seed `20260724`；
- model seeds `6 / 42 / 7777`；
- P4 27 epochs：`-20/-22/-24/-26/-28 dB` 各 3 轮，再 `mixed[-28,-19]` 12 轮；
- 同一 optimizer、batch/data pipeline、validation population；
- 同一 evaluator、threshold 与 post-processing；
- 冻结 cohort code identity；
- 不根据中间结果修改单独 run。

用户中断/基础设施失败只允许 same-identity resume 或按相同冻结身份完整重跑，不允许 outcome-driven protocol change。

## Critical Experiments

### E1 — A1 vs A2: trajectory alignment necessity

- 复用已有统一筛查/严格终点结果；
- 不新训练 A1；
- 作用：证明不是“更长 temporal receptive field”本身带来核心提升，而是跨时间、跨频率的显式 trajectory correspondence/alignment。

### E2 — A2 vs A3: global trajectory evidence necessity

| Model | seed 6 | seed 42 | seed 7777 |
|---|---|---|---|
| A2 | formal P4 | formal P4 | formal P4 |
| A3 | formal P4 | formal P4 | formal P4 |

这是唯一需要继续完成的内部多种子结构实验。

### E3 — Final model-family benchmark

| Model | seeds |
|---|---|
| FreqLineNetV3-current | 6 / 42 / 7777 |
| BiEGPGLGNetLite-current | 6 / 42 / 7777 |
| TrajLG-final | 复用 E2 winner 三个 seeds |

形成最终主表。

### E4 — Condition-specific mechanism analysis (no new training)

若现有 metadata 可靠，对正式 validation population 按固定规则查看：stable/easy、weak/low-SNR、drift、interrupted/reappearance、H0。

重点不是再选模型，而是判断 `A3-A2` 是否在 local evidence 弱或轨迹不完整条件下更明显。

若 metadata 不足，不重新造数据；退化为 per-SNR + 少量固定 qualitative cases。

## Minimal Gates

### G0 — Cohort integrity

A2/A3 六个中断 runs 必须从各自 `last.ckpt` 同身份续训，保持 variant、model/data seed、manifest、optimizer state、curriculum state、evaluator identity 不变。

若无法可靠恢复，不将不完整 run 混入正式 cohort；记录 incident 后按同一冻结身份重跑。

### G1 — Final structure: A3 or A2

Primary：Exact F1 的 three-seed paired evidence（same-seed delta + mean/std）。

Supporting：robust/per-SNR、±2bin gap、H0 FAR。

判定：

- A3 在三种子总体保持对 A2 的正向价值，且不存在系统性的 robust/H0 退化 → `TrajLG-final=A3`；
- 否则 → `TrajLG-final=A2`。

不设置更多逐指标门禁，不因单个 seed 波动继续扩架构。

### G2 — Claim-strength gate

最终 TrajLG 三个 checkpoint 上复核 No-Alignment / No-Memory / No-Restore inference probes：

- 若关闭相关模块后跨 seed 出现可重复的输出/Exact F1 变化，允许按实际幅度描述 runtime global-to-local restoration；
- 若 ablation invariance 持续，则只表述为 `trajectory-consistent representation shaping / local-global co-adaptation`，不得声称 runtime 主动“找回缺失线谱”。

G2 只约束论文 claim，不触发新训练或改模型。

## Formal Metrics

正式表保持紧凑：

- Exact precision / recall / F1；
- per-seed、mean/std、same-seed delta；
- ±2bin F1 与 exact-to-tolerant gap；
- robust F1 / per-SNR F1；
- H0 sample FAR；
- 参数量、统一硬件 latency/throughput。

line-width、LLA、topology、weak-visible/reappearance 只有在已有可靠实现和 metadata 时作为补充，不作为阻塞主实验的门禁。

## Paper-facing Model Story

若 A3 最终通过，方法章节只围绕三个递进矛盾：

1. **Local evidence is precise but fragile**：局部 ridge 表征保留窄线精确位置，但低 SNR、漂移、衰落会破坏单点/短时观测；
2. **Trajectory correspondence answers where the same line moved**：在 L3 显式建立跨时间、跨频率对应，避免固定 frequency-bin temporal modeling 对漂移失配；
3. **Global trajectory evidence selectively restores local evidence**：把对齐后的轨迹证据压缩为 compact memory，再依据局部证据、不确定性、local-global agreement 与邻域支持，有界地回写 L3。

若 A3 未通过，则故事收敛为 A2：`Local Ridge Evidence + Trajectory Alignment`，不为了保留预设故事继续堆模块。

## Acceptance Criteria

- [x] F0 严格 last-checkpoint 重评完成，survivor 记录明确；
- [x] A2/A3 六个正式 run 身份已冻结并启动；
- [ ] 六个中断 run same-identity resume 后补齐至严格 27 epochs；
- [ ] A2/A3 给出 per-seed、same-seed delta、mean/std 与 supporting metrics；
- [ ] 按 G1 冻结最终 TrajLG=A2 或 A3；
- [ ] 当前 FreqLine/B0 六个 baseline runs 完成；
- [ ] 最终三模型表完成；
- [ ] 最终 TrajLG 三 checkpoint 的 mechanism probes 完成并按 G2 约束 claim；
- [ ] 输出 retain/drop 决定、关键实验—主张映射、限制与 artifact index。

## Out of Scope

- A1/A4/A5 的正式多种子复核；
- A3+ThinDecoder 临时新变体；
- DSwin / deformable sampling；
- memory token/head/layer/lag sweep；
- loss redesign / broad hyperparameter search；
- dataset regeneration；
- outcome-driven epoch extensions；
- 为了表格完整度新增与核心科学问题无关的实验。

## Blocking Open Questions

None. 当前执行点是：**从六个 A2/A3 `last.ckpt` 按 frozen P4 identity 续训至 27 epochs。**
