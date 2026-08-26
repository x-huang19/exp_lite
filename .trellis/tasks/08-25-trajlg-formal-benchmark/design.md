# Design — TrajLG Formal Benchmark and Final Model Selection

## 1. Why the formal task is split into two comparisons

结构筛查和最终模型族对比回答的是两个不同问题，正式阶段不应混成一张大表：

1. **A2 vs A3** 回答内部建模问题：compact global trajectory context + Restore-L3 是否值得保留；
2. **FreqLine / BiEG / TrajLG-final** 回答外部模型问题：最终新方案是否优于当前系统与强参考。

先做内部结构选择，再做外部比较，可以避免为了论文表格完整而重复 A1/A4/A5 等已经完成职责的实验。

## 2. Formal cohort identity

正式运行共用：

- semantic-v3 manifest + data seed `20260724`；
- P4 27-epoch curriculum；
- model seeds `[6,42,7777]`；
- frozen optimizer/data lifecycle；
- one evaluator/threshold/post-processing policy；
- current `exp` code state or explicit cohort commit；
- collision-safe run directory and provenance artifacts。

同一 cohort 内不改变以上身份。基础设施失败可以按相同身份重跑；模型结果差不能成为改协议的理由。

## 3. F0: existing-checkpoint endpoint reconciliation

当前 screening table 使用各 run 的 `best_anchor` checkpoint，而原始 screening 设计强调共同的 5-epoch endpoint。两者必须先区分。

F0 只读取已有 checkpoint：

`P1 B0/A1/A2/A3/A4 -> last checkpoint -> unified evaluator`

输出：

- `best_anchor` table：保持历史；
- `last_epoch` table：新生成；
- 相邻差分对照。

只有在 last-epoch 排名改变 A3/A2 或 A4/A3 的方向时，才重新讨论 survivor。这是防止 checkpoint selection 影响模型结论所必需的唯一前置检查。

## 4. F1: A2/A3 causal confirmation

### A2

`Local ridge evidence -> L3 trajectory alignment -> plain decoder`

代表已经证明有价值的轨迹桥梁，但不引入全局 memory/readout。

### A3

`Local ridge evidence -> L3 trajectory alignment -> compact global trajectory context -> Restore-L3 -> plain decoder`

A3 只在 A2 之上增加全局轨迹上下文与其最小有效回写，因此三种子 `A3-A2` 是最终 Global 设计最关键的证据。

### Why A4 is not repeated

A4 的作用已经由 `A4-A3` 短筛回答；它不是当前最小 survivor，且额外 L2 restore 不属于论文核心设计所必需。除非 F1 显示新的细尺度定位问题，否则不重新训练 A4。

### Why A1/A5 are not repeated

- A1 已作为 blind temporal control 完成职责；
- A5 属于 decoder refinement，不决定当前 Local-Global 主故事；
- 重新跑它们只增加计算量，不改变 A2/A3 最终选择。

## 5. F2: final model-family comparison

F1 选出的 TrajLG-final 与当前代码的：

- FreqLineNetV3；
- BiEGPGLGNetLite；

在相同 P4 cohort 下比较。

TrajLG-final 的三个 seed 直接复用 F1，不重复训练。因此最终正式模型族表仍然是标准的“三模型 × 三种子”，但额外的 A2 训练仅用于内部结构归因。

## 6. Metrics and interpretation

### Primary model-selection evidence

- Exact F1：决定最终结构；
- same-seed delta 与 mean/std：判断增益是否只来自一个 seed。

### Supporting evidence

- ±2bin F1 / gap：区分“检测到但位置偏”与真正 Exact 提升；
- robust/per-SNR：判断收益是否跨难度持续；
- H0 sample FAR：避免通过过度报线获得提升；
- 参数量与同硬件 latency/throughput：给出代价。

这些 supporting metrics 用于解释和发现系统性退化，不设计成一组相互独立的机械门禁。

## 7. Mechanism validation and story discipline

当前 inference probes 已出现明显 ablation invariance。正式阶段不额外设计新训练去“修”这个现象，只跨三个 seed 复核。

最终有两种合法叙述：

### Case A — inference dependence becomes visible

可以描述 compact global trajectory context 在推断时参与局部恢复，但只按实际探针幅度表述。

### Case B — ablation invariance persists

论文将模块解释为 joint optimization 中的 trajectory-consistent representation shaping / local-global co-adaptation，而不使用“runtime retrieval of missing lines”这种更强说法。

两种结果都保留训练消融事实。

## 8. Paper story if A3 wins

建议最终方法章节逻辑按问题递进，而不是按代码文件排列：

1. **Local evidence limitation**：局部窄带检测面对弱化/漂移缺乏长期结构；
2. **Trajectory correspondence**：在 L3 显式建立跨时间、跨频率对应，解决固定频率时间建模的不足；
3. **Global trajectory abstraction**：将对齐证据压缩为 compact global context，避免粗 L5 或完整 T×F 全局注意力；
4. **Selective restoration**：只把全局上下文回写 L3，兼顾全局一致性和细线定位；
5. **Minimal architecture evidence**：A1→A2→A3 正向，A4 无增益，因此保留最小有效结构。

这条路线的创新重点是**局部精确证据与轨迹级全局上下文如何连接**，而不是单独宣称某个 memory/attention 算子新颖。

## 9. Deferred branch

DSwin/deformable sampling 作为后续 trajectory correspondence 的连续采样升级单独立项。只有当前 A2/A3 core 完成正式选择后，才比较离散 offset 与 fractional deformation；不进入本 formal cohort。
