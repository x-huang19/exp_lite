# TrajLG Structure-Validation Program

## Goal

在统一数据、评估器和训练协议下，确定一套**最小、有效、可解释**的线谱检测结构，并形成能够支撑期刊论文的局部—全局建模主线。

本任务不追求把所有可用模块都跑一遍，而是回答两个核心科研问题：

1. 相比仅在固定频率位置做时间建模，**显式时间—频率轨迹对齐**是否更适合线谱这种随时间漂移的目标结构？
2. 在轨迹对齐之后，**紧凑全局轨迹上下文 + 中尺度局部回写**是否能稳定改善检测，而不是依赖更深、更粗或更多层级的全局融合？

最终目标是得到一个结构上简洁、实验链路清楚、能够回答“为什么这样设计”的最终模型，而不是完整穷举所有变体。

## Scientific Motivation

当前线谱检测的核心困难不只是低 SNR，而是局部证据和全局轨迹信息之间存在断层：

- 局部卷积擅长识别窄带 ridge，但在线谱变弱、局部中断时容易失去证据；
- 同一目标的线谱会随时间跨 frequency bin 漂移，固定频率 temporal mixing 无法显式建立跨频率对应；
- 过深 L5 的频率分辨率过粗，2–5 Hz 量级的真实轨迹变化容易被压缩；
- 直接把全局上下文恢复到很细尺度可能增加覆盖率，却损伤细线精确定位。

因此本阶段采用的建模主线为：

`Local ridge evidence -> trajectory-aligned representation -> compact global trajectory context -> relation-gated L3 restoration -> precise segmentation`

也就是先保留局部精细证据，再在轨迹仍可分辨的中间尺度建立对应关系，随后形成紧凑全局上下文，并只在必要尺度反哺局部检测。

## Current Evidence

### Structure semantics

构造期 A-rung 已完成语义修复：

| Rung | Definition | Causal question |
|---|---|---|
| B0 | 当前 BiEGPGLGNetLite | 当前系统参考 |
| A1 | matched scaffold + direct L3 temporal readout | 普通 L3 时间混合是否有价值 |
| A2 | A1 + correlation/alignment | 显式轨迹对齐是否有价值 |
| A3 | A2 + compact Memory + Restore-L3 | 紧凑全局轨迹上下文是否有额外价值 |
| A4 | A3 + Restore-L2 | 更细尺度回写是否继续有价值 |
| A5a/A5b | decoder/head refinement | 当前阶段不再自动推进 |

A1/A2 共享 decoder/head/loss scaffold；inactive modules 不再作为可训练死分支存在；A2 使用 `offset_logits` 驱动 valid-only alignment；A3 首次提供 Memory 的有效 Restore-L3 readout。

### Screening result

固定 `-20 dB`、5 轮、model seed `7777` 的现有统一评估：

| Rung | Exact F1 | ±2bin F1 | H0 FAR | Robust F1 |
|---|---:|---:|---:|---:|
| B0 | 0.5123 | 0.8269 | 12.17% | 0.3778 |
| A1 | 0.4900 | 0.8958 | 13.83% | 0.4646 |
| A2 | 0.5441 | 0.8847 | 9.83% | 0.4270 |
| A3 | **0.6194** | 0.8261 | 9.83% | 0.4282 |
| A4 | 0.6113 | 0.8729 | **8.33%** | 0.4294 |

当前相邻结论：

- `A2 - A1 = +5.4` Exact-F1 点：保留轨迹对齐；
- `A3 - A2 = +7.5` 点：A3 是当前最大增益的最小候选结构；
- `A4 - A3 = -0.8` 点：当前不保留 Restore-L2；
- A5a/A5b 不再为了补齐阶梯而继续训练。

因此当前筛查幸存者为 **A3**。

### Mechanism caveat

A3/A4 的冻结 checkpoint 上，关闭 alignment、Memory 或 restore 对推断结果影响很小。现有证据支持“这些模块通过训练期共同适应塑造更具轨迹一致性的表示”，但尚不支持“Memory 在推断时作为独立强检索通路主动找回断线”这一强机制表述。

该现象必须作为正式结论的一部分保留，不为了匹配原始设想而改写。

## Remaining Critical Questions

只保留会改变最终模型或论文主线的问题：

1. 当前快筛表来自各自 `best_anchor` checkpoint，而不是严格统一的第 5 轮 checkpoint；需要用已有 last checkpoint 做一次统一 evaluator 重评，确认 A3 survivor 不受 checkpoint selection 影响。
2. A3 的明显提升目前主要出现在 anchor Exact F1，robust split 上 A2/A3/A4 基本持平；需要正式 27 轮、多种子课程确认其是否在更困难 SNR 分布下仍有稳定价值。
3. 推断消融不敏感是否跨种子持续存在，将决定最终论文对 Global/Memory 的机制措辞。

弱可见/重现子集只有在现有 semantic-v3 元数据可以可靠接入时才进入正式分析；不为补指标重新生成数据。

## Requirements

### R1 — Evidence reconciliation before new training

- 使用当前统一 evaluator 重评 B0/A1/A2/A3/A4 的第 5 轮/last checkpoint；
- 与现有 best-anchor 表并列保存，不覆盖历史筛查工件；
- 若 `A3-A2` 正增益或 `A4-A3` 停止结论发生实质反转，则更新 survivor；否则正式冻结 A3。

这是正式训练前唯一的前置科研门禁。

### R2 — Core structure confirmation

正式结构确认只比较 A2 与 A3：

- 协议：P4 27 轮；
- data seed：`20260724`；
- model seeds：`[6, 42, 7777]`；
- 同一 semantic-v3 manifest、同一 optimizer/curriculum、同一 evaluator、同一 threshold/post-processing。

主问题：`A3 - A2` 是否在多种子和更完整 SNR 课程下保持正向价值。

主指标为 Exact F1；辅助检查 robust/per-SNR、±2bin gap 与 H0 FAR。只有出现系统性的 robust/H0 恶化时才否定结构，不增加额外防御性门禁。

### R3 — Final external benchmark

结构冻结后，只比较三类最终模型：

- 当前 FreqLineNetV3；
- 当前 BiEGPGLGNetLite（B0）；
- 最终 TrajLG（A3；若 R2 失败则回退 A2）。

FreqLine 与 B0 各训练 seeds `[6,42,7777]`；最终 TrajLG 直接复用 R2 的三种子结果，不重复训练。

历史 `val_line_f1=0.9303` 只放在独立背景表，不作为正式可比结果。

### R4 — Mechanism and paper-facing interpretation

对最终 TrajLG 的三个正式 checkpoint 运行已声明的 inference probes，不新增训练：

- 若跨种子关闭模块均几乎不改变输出，则论文将 Global/Memory 表述为**训练期轨迹一致性塑形/局部—全局协同表征**；
- 若正式训练后推断依赖增强，再据真实结果更新机制表述；
- 不声称在 fully invalid occlusion 像素内部恢复真实线谱。

最终论文主线优先强调：

1. 局部窄带证据不足以处理漂移与弱化；
2. 在 L3 显式建立跨时间、跨频率轨迹对应；
3. 将对齐后的证据压缩成紧凑全局轨迹上下文；
4. 只在 L3 做关系门控回写，形成最小有效的局部—全局融合结构。

## Key Gates

只保留两个关键门禁：

1. **Pre-formal gate**：last-checkpoint 重评不能推翻当前 A3 相对 A2 的正增益与 A4 停止结论；若推翻则先修正 survivor。
2. **Final structure gate**：A3 在三种子 P4 中总体保持对 A2 的正向价值，且没有系统性 robust/H0 退化，则 A3 定稿；否则回退 A2。

除这两个门禁外，不因单个辅助指标、单次曲线抖动或某个机制诊断自动增加训练分支。

## Acceptance Criteria

- [ ] last-checkpoint 与 best-anchor 双表完成，survivor 结论有明确记录；
- [ ] A2/A3 三种子 P4 结果完整，给出 per-seed、mean/std 与 same-seed delta；
- [ ] 最终 FreqLine/B0/TrajLG 三模型正式表完成；
- [ ] H0、robust/per-SNR、Exact-vs-tolerant 与基础效率结果可复核；
- [ ] 最终三种子 TrajLG inference probes 完成并形成一致的机制措辞；
- [ ] 父任务输出最终模型选择、模块级证据链、限制与论文故事摘要。

## Out of Scope

- 为了完整阶梯而继续 A5a/A5b；
- A4 的多种子复核，除非后续正式结果出现新的精细定位瓶颈；
- DSwin/deformable offset；
- 大规模 loss/hyperparameter 搜索；
- 数据重新生成；
- 将历史 0.9303 与当前正式 cohort 混合统计。

## Blocking Open Questions

None. 下一步从已有 checkpoint 的统一 last-epoch 重评开始。
