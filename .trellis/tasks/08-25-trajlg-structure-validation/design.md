# Design — TrajLG Structure-Validation Program

## 1. Program role

父任务负责把已经完成的模型语义修复、统一评估、结构筛查和后续正式 benchmark 串成一条科研证据链。历史子任务的结果不回写、不重解释；新的审阅结论写入父任务 `research/`，下一阶段执行契约写入 `prd.md` / `design.md` / `implement.md`。

当前子任务状态对应的逻辑顺序是：

1. `08-25-trajlg-semantics-fixes`：已完成核心图语义修复；
2. `08-25-trajlg-evaluation-harness`：已建立统一 count-based evaluator、adapter、protocol 与 runner；
3. `08-25-trajlg-structure-screening`：已完成 B0/A1/A2/A3/A4 的短筛与机制探针，筛查幸存者为 A3；
4. `08-25-trajlg-formal-benchmark`：作为下一阶段执行任务，按本次审阅后的精简计划更新。

父任务不直接承载新的模型代码实现。

## 2. Paper-facing modeling story

### 2.1 Problem formulation

线谱在时频图上表现为窄而连续的目标轨迹。传统局部检测能够识别清晰 ridge，但存在三个结构性缺点：

1. **局部证据易断**：弱线、低 SNR、短时遮蔽使当前时刻的局部 ridge 证据不足；
2. **同频时间建模无法跟随漂移**：同一线谱随时间跨 frequency bin 移动，固定频率 temporal operator 不显式建立 `(t,f) -> (t+lag,f+offset)` 的对应；
3. **粗尺度 global context 难以精确反哺细线**：L5 看得远但频率分辨率过粗，直接向更细尺度大范围回写又容易牺牲窄线定位。

因此最终设计不是“再堆一个更强的 Transformer”，而是解决局部与全局之间缺少**轨迹桥梁**的问题。

### 2.2 Proposed hierarchy

最终叙述统一为四层：

#### Local evidence

局部 ridge encoder 提取高分辨率窄带证据，负责回答“当前位置是否像线谱”。它保留精确频率位置，是后续全局建模的观测基础。

#### Trajectory correspondence

在 L3 这一仍能分辨 2–5 Hz 漂移的中间尺度，计算 temporal lag × frequency offset 的相关结构，并使用 learned `offset_logits` 对齐邻近时间证据。

这一层解决的是：

> 不是在同一个频率位置看更长时间，而是找到同一条线在下一时刻可能移动到的位置。

#### Compact global trajectory context

将对齐后的 L3 证据压缩为少量竞争式 memory tokens，使网络获得跨整个观察窗口的紧凑全局表征，而不在完整 `T×F` 网格做昂贵全局注意力。

论文中建议优先称为 **compact global trajectory context**；代码保留 `TrajectoryMemory`。这样既准确描述功能，也避免在当前推断探针证据不足时过度暗示“显式检索式记忆”。

#### Relation-gated local restoration

全局上下文只通过关系门控恢复到 L3。它的目的不是替代局部观测，而是让中尺度局部表示结合全局轨迹一致性后再进入 decoder。

当前 A4 表明继续 Restore-L2 并没有提升 Exact F1，因此最终故事强调：

> 全局信息应在“足够精细但不过度局部”的尺度回写，而不是层级越多越好。

## 3. Why A3 is the current minimal candidate

当前筛查结果形成了非常适合论文的递进证据：

`A1 -> A2 -> A3 -> A4`

- A1：只增加普通 L3 时间混合，Exact F1 不升；
- A2：加入跨频率轨迹对应，Exact F1 +5.4 点；
- A3：加入紧凑全局轨迹上下文 + Restore-L3，再 +7.5 点；
- A4：再向 L2 回写，Exact F1 -0.8 点。

因此当前数据支持的不是“所有模块都有效”，而是一个更强的最小结构故事：

`local detection -> trajectory alignment -> compact global context -> one necessary restoration scale`

这种结果比 Full-model 堆叠更符合期刊建模逻辑，因为每个保留模块都有对应的前驱不足和相邻实验依据。

## 4. Mechanism interpretation

冻结 checkpoint 的 inference probes 显示，单独关闭 alignment/Memory/restore 对输出影响很小。设计文档因此采用两层结论：

### 已有证据可以支持

从头训练时，A2/A3 的结构差异确实改变最终模型性能；这些模块参与了表示学习与训练期共同适应。

### 当前不能支持

不能把 A3 描述成已经证明“测试时 Memory 实时检索历史并直接恢复断线”。如果正式三种子 checkpoint 仍然保持消融不变性，论文机制统一表述为：

> trajectory-aware global context shapes a more trajectory-consistent local representation through joint optimization and gated local-global fusion.

机制探针用于决定措辞，不用于推翻训练消融本身。

## 5. Streamlined experiment architecture

### Stage E0 — checkpoint evidence reconciliation

不训练。对 B0/A1/A2/A3/A4 的 last checkpoint 使用统一 evaluator 重评，并与现有 best-anchor 表并列。

目的只有一个：确认当前 A3 survivor 没有由 checkpoint selection 造成排序偏差。

### Stage E1 — core structure confirmation

只训练 A2 与 A3，三 seeds、同一个 27-epoch P4 curriculum。

这是最终结构选择最关键的实验，因为它直接验证：

`trajectory alignment` 与 `trajectory alignment + compact global context/Restore-L3`

谁应该成为最终主干。

不重复 A1、A4、A5 的多种子训练：

- A1 已用于证明盲时间混合不足；
- A4 已不属于当前最小候选；
- A5 不是当前核心局部—全局故事所必需。

### Stage E2 — final model-family comparison

E1 选定最终 TrajLG 后，只额外训练当前 FreqLineNetV3 和 B0，各三 seeds。TrajLG 结果直接复用 E1。

最终报告三模型：

`FreqLineNetV3 vs BiEGPGLGNetLite vs TrajLG-final`

这一步回答“新建模路线是否优于当前系统/强参考”，不再承担模块归因。

### Stage E3 — mechanism and qualitative views

无新增训练。对正式 TrajLG checkpoint 运行 inference probes，并从固定验证集抽取少量稳定线、漂移线、弱线/重现（若元数据可靠）、H0 案例。

这一阶段只服务于解释和论文图，不产生新的 architecture promotion branch。

## 6. Evaluation focus

为了保持实验紧凑，正式选择只关注会改变模型结论的指标：

- **Primary**：Exact F1；
- **Localization support**：±2bin F1 / exact-to-tolerant gap；
- **Generalization support**：robust F1 与 per-SNR；
- **Safety against over-detection**：H0 sample FAR；
- **Final reporting**：参数量、统一硬件 latency/throughput，已有 LLA/line-width 在可比实现下作为补充。

weak-visible / reappearance 只有在现有 semantic-v3 元数据可以无歧义接入时使用；不为了补齐表格重新生成数据。

## 7. Decision philosophy

本阶段避免层层防御性 gate。只保留两个真正会改变研发路线的决策点：

1. last-checkpoint 重评是否推翻 A3 survivor；
2. 多种子 P4 下 A3 是否稳定优于 A2且没有系统性 robust/H0 退化。

其他指标用于解释，而不是自动触发新实验。

## 8. Deferred design work

DSwin / deformable fractional offset 仍是合理的后续方向，但只有在当前 TrajLG core 被正式确认以后单独开启。它应作为 trajectory alignment 的连续采样升级，而不是和本轮 Memory/Restore 结构选择混在一起。

同理，A3+ThinDecoder、loss redesign、广泛超参搜索都不进入当前最终模型选择任务。
