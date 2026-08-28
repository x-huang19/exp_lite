# Paper Story and Critical Evidence Map

## Purpose

该文档固定本阶段的科研叙事和“主张—实验”映射，防止后续执行 agent 在训练推进过程中重新扩张结构、增加无必要门禁，或把尚未被实验支持的机制写成既定事实。

## 1. Central scientific story

线谱检测同时依赖两类职责不同的证据：

### Local ridge evidence — where is the line?

线谱在时频图中表现为窄带、细长的局部 ridge。高分辨率局部表示适合保留：

- 精确频率位置；
- 局部峰谷/对比；
- 短时连续性；
- 窄线形态。

但弱 SNR、频率漂移和短时衰落会造成局部证据变弱、断裂或消失。

### Trajectory-level global evidence — is this local evidence supported by a persistent line?

真实线谱与随机噪声峰的重要区别不只是单个点的强度，而是较长时间范围内的轨迹一致性：持续、缓慢漂移、允许短时缺失并可重新出现。

因此本文的 global context 不是普通 image-level semantic，而是 **global trajectory-consistency evidence / trajectory-level existence evidence**。

### Relation-gated local restoration — when should global evidence modify local evidence?

全局轨迹表示较粗，不直接负责一像素/窄带定位。它只通过有界 relation gate 校准局部表示，避免“看到整体趋势就强行补线”。

最终主线：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Compact Trajectory-level Global Evidence
→ Relation-Gated Restore-L3
→ Simple Decoder
```

一句话：

> Local evidence tells where the line is; trajectory-level global evidence tells whether that local evidence is supported by a persistent line.

## 2. Terminology boundary

当前实现没有独立 `global existence classifier/head`。

允许：

- trajectory-level existence evidence；
- global trajectory-consistency evidence；
- compact trajectory context；
- selective global-to-local restoration。

除非未来真的新增并验证显式 head，否则不要写：

- global existence prediction；
- explicit line-existence classifier；
- global branch directly predicts whether a line exists。

## 3. Why L3 is the reasoning scale

轨迹推理应放在 **trajectory geometry 仍可辨识的最低分辨率尺度**，而不是默认放在最深语义层。

当前输入约 1 Hz/bin；L5 约 8 Hz/cell，2–5 Hz 漂移不足一个 cell。L3 仍保留漂移和短时中断的几何可辨识性，同时已经足够紧凑，可以做长程关系建模。

因此论文中应把 L3 解释为 geometry-aware reasoning scale，而不是“实验发现 L3 更好”的纯经验选择。

## 4. Scientific claim → critical evidence

| Claim | Required evidence | New training? | Decision role |
|---|---|---:|---|
| 单纯扩大 temporal receptive field 不足 | A1 vs A2 既有统一筛查/严格终点 | No | 支持 trajectory alignment 必要性 |
| 对齐后仍需要 trajectory-level global evidence | A2 vs A3，P4，seeds 6/42/7777 | Yes, current core | 决定 A2/A3 |
| 最终建模路线优于 current detector family | FreqLine-current / BiEG-current / TrajLG-final，统一 P4 三 seeds | Yes for baselines | 最终主结果 |
| global evidence 主要帮助弱/漂移/短缺失局部证据 | A2 vs A3 condition-specific analysis | No | 机制解释，不选模型 |
| runtime 中 memory/restore 主动参与恢复 | No-Memory / No-Restore / No-Alignment probes across final seeds | No | 只决定 claim 强度 |

## 5. Minimal gates

### G0 — Cohort integrity

中断的 A2/A3 六个 runs 只允许 same-identity resume。无法可靠恢复时，按同一 frozen identity 重跑该 run，不拼接不同协议结果。

### G1 — Final structure

A3 在三 seeds 的 paired Exact F1 总体保持正向，且没有系统性 robust/H0 退化，则保留 A3；否则退回 A2。

不设置逐指标机械阈值，不因为单 seed 波动继续 A4/A5/DSwin。

### G2 — Claim strength

若 inference ablation 在三个 final seeds 上显示可重复输出/Exact 变化，可按实际幅度描述 runtime global-to-local restoration；若 ablation invariance 持续，则只写 joint optimization 下的 trajectory-consistent representation shaping / local-global co-adaptation。

G2 不触发新训练，也不重新选模型。

## 6. What not to add in this task

除非用户新开任务，否则不要新增：

- A1/A4/A5 多种子正式训练；
- A3+ThinDecoder 新变体；
- DSwin/deformable fractional sampling；
- memory token/head/layer/lag sweep；
- 新 loss；
- dataset regeneration；
- topology/line-width 等新指标作为阻塞门禁；
- outcome-driven epoch extension。

## 7. Result-dependent final story

### If A3 wins

论文方法主线为：

1. Local evidence is precise but fragile；
2. trajectory correspondence answers where the same line moved；
3. compact global trajectory evidence summarizes long-range persistence；
4. relation-gated Restore-L3 selectively calibrates uncertain local evidence；
5. simple decoder preserves the minimal effective architecture。

### If A3 does not win

论文故事收敛为 A2：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Simple Decoder
```

不得为了保留预设 Local-Global 故事继续增加 A4/A5/新 memory 设计。

## 8. Evidence discipline for execution agents

执行 agent 每次更新 Trellis 结论时遵守：

1. 先写事实：运行身份、checkpoint、指标、artifact；
2. 再写解释：该结果回答哪个 scientific question；
3. 明确区分 observation / inference / paper claim；
4. 只有 G1 能改变最终结构；
5. 只有 G2 能改变 runtime mechanism 的表述强度；
6. 中途训练曲线只用于健康诊断，不用于改协议或提前制造结论。
