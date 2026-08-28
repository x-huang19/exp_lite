# Paper Story and Critical Evidence Map

## Purpose

固定科研叙事、主张—实验映射与结果依赖分支，防止执行 agent 在训练推进中扩大实验数量或把未被结果支持的机制写成事实。

完整执行树见：

`adaptive-gpu45-execution-plan.md`

---

## 1. Central scientific story

### Local ridge evidence — where is the line?

线谱在时频图中表现为窄带、细长 ridge。高分辨率 local representation 保留：

- 精确频率位置；
- 局部对比；
- 短时连续性；
- 窄线形态。

但低 SNR、频率漂移和短时衰落会使局部证据弱化、断裂或消失。

### Trajectory correspondence — where did the same line move?

真实线谱允许跨相邻频率缓慢漂移，因此固定 frequency-bin 的 temporal modeling 不能等价于轨迹建模。

L3 保留足够 trajectory geometry，显式 cross-time / cross-frequency correspondence 用于对齐同一线谱的局部证据。

### Trajectory-level global evidence — is the local evidence supported by a persistent line?

真实线谱与随机噪声峰的重要差异是长时间轨迹一致性：持续、缓慢漂移、允许短时缺失并重新出现。

因此本文的 global context 是：

- `global trajectory-consistency evidence`；
- `trajectory-level existence evidence`。

不是普通 image-level semantic，也不是独立 global existence classifier。

### Global-to-local calibration — how should global evidence affect precise localization?

论文不预设“global context 必须以 additive residual 写回 local feature”。正式结果将区分：

1. additive Restore-L3 已能同时提高 trajectory evidence 与 Exact localization；
2. global evidence 有 tolerant/trajectory benefit，但 additive restore 损伤 Exact localization；
3. global evidence 本身没有稳定额外价值。

只有第 2 类结果才允许 A3LP localization-preserving follow-up。

---

## 2. Core method chain

初始假设：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Compact Trajectory-level Global Evidence
→ Selective Global-to-Local Calibration
→ Simple Decoder
```

最终链路必须服从实验：

- A3 wins → 保留 compact memory + additive Restore-L3；
- A3LP wins → 保留 compact memory，但 global evidence 只 modulation local representation；
- A2 wins → 收敛到 Local Ridge Evidence + Trajectory Alignment。

---

## 3. Why L3 is the reasoning scale

轨迹推理应放在：

> **the coarsest scale where trajectory geometry remains observable.**

当前输入约 1 Hz/bin；L5 约 8 Hz/cell，2–5 Hz 漂移不足一个 cell。L3 仍可表示漂移与短时中断，同时足够紧凑，可聚合长程关系。

因此 L3 是 geometry-aware reasoning scale，而不是纯经验层选择。

---

## 4. Scientific claim → minimum evidence

| Claim | Required evidence | New training? | Decision role |
|---|---|---:|---|
| 单纯扩大 temporal receptive field 不足 | A1 vs A2 已有 screening/strict endpoint | No | trajectory alignment 必要性 |
| 对齐后 global trajectory evidence 是否有额外价值 | 当前 P4 A2 vs A3 strict-last 3 seeds | 只补完已有 seed42 | G1 核心结构分类 |
| global evidence 是否“附近正确但 Exact 受损” | Exact vs F1@1/2bin paired delta | No | 只决定是否允许 A3LP |
| P4 高 H0 是否只是 calibration shift | threshold/H0 diagnostic，仅触发时 | No | 决定 P4 或 P5_H0 |
| localization-preserving global calibration 是否必要 | A3LP 42→6→7777 only on disagreement | Conditional | 只在 localization mismatch 分支 |
| 最终路线优于 current detector family | FreqLine/B0/TrajLG seed6/42；第三 seed 仅冲突时 | Yes for baselines | 最终主结果 |
| runtime memory/restore 是否独立参与 | final model inference probes，先 42/6 | No | 只约束 claim 强度 |

---

## 5. Minimal gates

### G0 — Execution integrity

- GPU4/5 only；
- same-identity resume；
- active protocol frozen；
- background jobs completion-wakeup，不 busy-poll。

不是性能门禁。

### G1 — Architecture classification

P4 A2/A3 strict-last 结果只分三类：

1. A3 core-positive；
2. localization mismatch；
3. no meaningful global benefit。

不为单 seed 波动增加 A4/A5/DSwin。

### G2 — Adaptive confirmation

所有新训练：

```text
seed42 → seed6 → seed7777 only if disagreement
```

第三 seed 只解决冲突。

H0 threshold diagnostic 是 protocol sanity，不作为额外模型 gate。

---

## 6. Result-dependent paper story

### Case A — A3 wins

允许写：

1. Local evidence 精确但脆弱；
2. trajectory correspondence 对齐跨频率移动；
3. compact trajectory memory 聚合长程一致性；
4. relation-gated Restore-L3 有界地把 global context 写回 local representation；
5. simple decoder 保持最小结构。

仍不能把 memory 算子本身作为创新。

### Case B — A3LP wins

论文应把最重要的 Local-Global 结论改写为：

> Global trajectory evidence should calibrate local ridge evidence without directly injecting coarse spatial content into precise localization features.

允许强调：

- A3 的 tolerant benefit 说明 trajectory-level global evidence 有价值；
- A3LP 的 Exact 恢复说明 global-to-local connection 方式比“有没有 global context”更关键；
- global evidence 通过 local-global agreement 有界 modulation local feature。

不得声称 A3LP “重建缺失线”，除非 inference probe 直接支持。

### Case C — A2 wins

故事收敛为：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Simple Decoder
```

主要贡献转为：线谱漂移下显式跨时间/跨频率 correspondence 比 blind temporal modeling 更合理。

不要继续救 global branch。

### Case P — P4 protocol failure

P4 失败结果必须完整保留。

若 P5_H0 通过，只能写：

- P4 的高 sensitivity 导致 H0 negative exposure 不足；
- P5_H0 是独立、预先限定的 single-factor correction；
- 不把 P5 伪装成原 P4。

如果 P5_H0 probe 失败，停止实验搜索并记录限制。

---

## 7. Terminology boundary

允许：

- local ridge evidence；
- trajectory correspondence / alignment；
- trajectory-level existence evidence；
- global trajectory-consistency evidence；
- selective global-to-local calibration；
- localization-preserving modulation（仅 A3LP 实际胜出时）。

未经证据不要写：

- global existence prediction；
- explicit line-existence classifier；
- global branch directly predicts whether a line exists；
- runtime retrieval/reconstruction of missing lines。

---

## 8. Claim-strength evidence

final model 的 inference probes 先用 seeds 42/6：

- No-Alignment；
- No-Memory（若 final 含 memory）；
- No-Restore（若 final 含 restore）。

两 seed 结论一致即停止；冲突才看 7777。

若 ablation 有可重复输出/Exact 变化：按实际幅度描述 runtime participation。

若 ablation invariance 持续：只写 `trajectory-consistent representation shaping / local-global co-adaptation during joint optimization`。

---

## 9. What not to add

禁止：

- GPU0-3 / GPU6-7；
- A1/A4/A5 多 seed 重跑；
- ThinDecoder rescue；
- DSwin / deformable sampling；
- memory/head/depth/lag sweep；
- loss redesign；
- broad protocol sweep；
- dataset regeneration；
- outcome-driven epoch extension；
- 因“论文表格需要”机械补第三 seed。

---

## 10. Evidence discipline for execution agents

每次更新 Trellis：

1. 先写 observation：run identity / checkpoint / metric / artifact；
2. 再写 inference：该结果回答哪个 scientific question；
3. 最后写 paper claim，且不能强于证据；
4. G1 决定当前 architecture class；
5. G2 只决定是否需要第三 seed；
6. 中间曲线只做健康诊断，不用于改 protocol；
7. DSH background job 完成前不 busy-poll。
