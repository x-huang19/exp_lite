# TrajLG Formal Benchmark and Final Model Selection

## Goal

在不继续扩张模型阶梯的前提下，完成最终 TrajLG 结构选择，并把它与当前 FreqLineNetV3、BiEGPGLGNetLite 放在同一正式协议下比较。

本任务只做两件真正必要的事：

1. 用多种子正式课程确认 **A2 vs A3**，决定最终局部—全局结构；
2. 用同一协议重新训练当前两个 baseline，形成最终三模型对比。

不把本任务变成新的架构搜索或大规模消融任务。

## Scientific Question

当前筛查已经给出：

- A2 相比 A1：显式 trajectory alignment 提升 Exact F1；
- A3 相比 A2：compact global trajectory context + Restore-L3 是当前最大单项增益；
- A4 相比 A3：Restore-L2 未继续改善 Exact F1。

因此正式阶段只需要确认一个核心问题：

> 在更完整 SNR curriculum 和不同初始化下，A3 是否稳定优于 A2，从而证明“轨迹对齐之后仍需要紧凑全局上下文与中尺度回写”？

如果成立，最终模型采用 A3；如果不成立，回退到更简单的 A2。

## Dependency

- `08-25-trajlg-structure-screening` 已提供 A3 screening survivor 与 handoff；
- 父任务的 `research/review-20260826-and-next-plan.md` 给出本轮审阅结论；
- 模型语义、统一 evaluator、protocol/runner 在正式 cohort 开始后冻结。

## Phase F0 — Evidence Reconciliation (No Training)

正式训练前，用现有 P1 checkpoint 完成一次严格 endpoint 对齐：

- 重评 B0/A1/A2/A3/A4 的第 5 轮/last checkpoint；
- 使用与当前筛查相同的统一 evaluator、validation population 和 threshold；
- 与现有 `best_anchor` 结果并列，不覆盖历史工件。

**唯一前置门禁**：若 last-checkpoint 结果实质推翻 `A3-A2 > 0` 或 `A4-A3 <= 0`，先更新 survivor；否则 A3 正式进入 F1。

## Phase F1 — Core TrajLG Confirmation

### Matrix

只训练 A2/A3：

| Model | seed 6 | seed 42 | seed 7777 |
|---|---|---|---|
| A2 | run | run | run |
| A3 | run | run | run |

统一协议：

- semantic-v3 data seed `20260724`；
- 27 epochs：`-20/-22/-24/-26/-28 dB` 各 3 轮，再 `mixed[-28,-19]` 12 轮；
- 同一 optimizer、data pipeline、validation population、threshold/post-processing、evaluator；
- 不根据中间结果修改单独 run。

### Decision

Primary：Exact F1。

Supporting：

- robust F1 / per-SNR；
- ±2bin F1 与 exact-to-tolerant gap；
- H0 sample FAR；
- 基础效率。

**最终结构门禁**：A3 在三种子总体上保持对 A2 的正向价值，且没有系统性 robust/H0 退化，则最终 TrajLG=A3；否则 TrajLG=A2。

不设置更多逐指标门禁，也不因单次波动继续扩展 architecture ladder。

## Phase F2 — Current-code Baseline Benchmark

F1 冻结最终 TrajLG 后，新增当前代码 baseline：

| Model | seeds |
|---|---|
| FreqLineNetV3-current | 6 / 42 / 7777 |
| BiEGPGLGNetLite-current (B0) | 6 / 42 / 7777 |
| TrajLG-final | 复用 F1 的 winner 三个 seed |

这一步形成最终三模型正式表，回答“新建模路线是否优于当前系统/强参考”。

历史 FreqLine `val_line_f1=0.9303` 只保留在独立 historical-reference 区域，不进入 current-code mean/std 或 paired delta。

## Phase F3 — Mechanism and Qualitative Validation (No New Training)

对最终 TrajLG 三个正式 checkpoint：

- 重复适用的 inference-ablation probes；
- 汇总关闭 alignment / Memory / Restore 对 Exact F1 和输出的影响；
- 若继续呈消融不敏感，则最终机制表述为训练期共同适应/轨迹一致性表征塑形，而不声称运行时独立检索；
- 从固定 validation population 中挑少量代表案例：稳定线、漂移线、弱线/重现（仅当元数据可靠）、H0。

完全 invalid 的 occlusion 像素不用于“恢复”主张。

## Formal Metrics

为了服务最终模型选择，正式表保持紧凑：

- Exact precision / recall / F1；
- ±2bin F1 与 exact-to-tolerant gap；
- robust F1 与 per-SNR F1；
- H0 sample FAR；
- 参数量、统一硬件 latency/throughput；
- per-seed、mean/std、same-seed delta。

LLA、line-width、weak-visible/reappearance 在已有数据和统一实现可可靠计算时作为补充，不作为必须补齐才能训练的防御性门禁。

## Paper-facing Model Story

若 A3 最终通过，正式结构叙述为：

1. **Local ridge evidence**：保留细窄线谱的精确局部观测；
2. **Trajectory alignment at L3**：在轨迹仍可分辨的尺度显式建立跨时间、跨频率对应；
3. **Compact global trajectory context**：把对齐后的轨迹证据压缩为少量全局 token；
4. **Relation-gated Restore-L3**：将全局轨迹一致性有节制地回写局部表示；
5. **Simple decoder**：不继续向 L2 强行恢复，保持最小有效结构。

如果 A3 未通过，则故事收敛为 Local + Trajectory Alignment（A2），不为了保留原设计而继续堆模块。

## Acceptance Criteria

- [ ] F0 last-checkpoint 重评完成，survivor 有明确记录；
- [ ] A2/A3 六个正式 runs 完成并给出 same-seed delta 与 mean/std；
- [ ] 最终 TrajLG 结构按预先规则冻结；
- [ ] 当前 FreqLine/B0 六个 baseline runs 完成；
- [ ] 最终三模型表包含 primary、robust/per-SNR、H0 与基础效率；
- [ ] 最终 TrajLG 三 checkpoint 的 mechanism probes 完成；
- [ ] 输出最终 retain/drop 决定、模型故事、限制和 artifact index。

## Out of Scope

- A4/A5 的正式多种子复核；
- A3+ThinDecoder 临时新变体；
- DSwin/deformable sampling；
- loss redesign / broad hyperparameter search；
- dataset regeneration；
- 根据正式结果选择性增加 epoch 或只重跑表现差的 seed。

## Blocking Open Questions

None. 从 F0 的已有 checkpoint 重评开始。
