# Design — TrajLG Formal Benchmark, Scientific Narrative and Final Model Selection

## 1. Scientific thesis

本任务不把 TrajLG 叙述成泛化的“Local-Global fusion network”，也不把 memory / attention / SSM 本身作为创新点。

线谱检测的核心矛盾是两类职责不同、尺度不同的证据：

- **Local ridge evidence** 回答“线具体在哪里”：窄带、细长、局部对比强、频率位置精确，但在低 SNR、频率漂移和短时衰落时容易变弱或消失；
- **Trajectory-level global evidence** 回答“这些局部响应能否被同一条真实线谱的持续轨迹解释”：真实线谱跨时间具有持续性、缓慢漂移、允许短时缺失并可重现，而随机噪声峰通常缺乏这种长程一致性。

因此本文核心命题是：

> **Local evidence tells where the line is; trajectory-level global evidence tells whether the local evidence is supported by a persistent line.**

注意：当前实现没有独立的 global existence classifier/head。论文使用 **trajectory-level existence evidence / global trajectory-consistency evidence** 描述表征层面的“存在性支持”，不得写成显式 `global existence prediction`。

最终建模链路应统一表述为：

```text
Local Ridge Localization
→ Trajectory Correspondence
→ Compact Trajectory-level Global Evidence
→ Relation-Gated Local Restoration
→ Simple Thin-Line Segmentation Readout
```

这比“Local → Global → Fusion”更准确，也与代码实际作用一致。

## 2. Why line-spectrum detection needs this decomposition

### 2.1 Local evidence is precise but fragile

局部窄带特征最适合保留：

- 精确频率位置；
- 窄带 ridge 形态；
- 局部能量/对比度；
- 短时连续性。

但低 SNR、漂移和短时衰落会造成局部证据不完整，因此：

```text
local appearance != persistent line existence
```

### 2.2 Global evidence must be trajectory-aware, not generic image context

本文的“global”不是普通图像分割中的 image-level semantic，也不是简单扩大感受野，而是：

> 某组局部响应能否在较长时间范围内形成一致的频率演化轨迹。

因此全局建模必须建立在 **跨时间 + 跨相邻频率的 correspondence/alignment** 之后，否则固定 frequency-bin 的时间建模会在 2–5 Hz 漂移下失配。

### 2.3 Global evidence should calibrate local evidence, not directly draw lines

全局轨迹表征是粗粒度的，不能替代一像素/窄带定位。最终设计采用 relation-gated residual restoration：只有当局部不确定性、局部—全局一致性和邻域支持共同允许时，全局上下文才校准局部表示。

这同时给出 H0 风险的自然解释：若全局分支无约束地“补线”，可能把结构化噪声变成假线，因此 H0 FAR 是必要护栏，但不扩张为一组额外门禁。

## 3. Why trajectory reasoning is placed at L3

轨迹推理应发生在：

> **the coarsest scale where the trajectory remains geometrically observable, rather than automatically at the deepest semantic scale.**

当前输入约 1 Hz/bin。L5 已约为 8 Hz/cell，2–5 Hz 漂移不足一个 cell；较短中断也被过度压缩。L3 仍保留足够的时频分辨率，使跨频率漂移和短时缺失在几何上可辨识，同时又比原始分辨率更适合长程聚合。

因此：

- L3：trajectory correspondence / alignment / compact global abstraction 的主尺度；
- L5：保留 coarse scene/deep context，但不作为唯一 global reasoner；
- L2：不默认追加全局恢复，除非核心实验显示 L3 回写仍存在明确细尺度定位缺陷。

## 4. Minimal model ladder and scientific meaning

正式阶段只保留能回答科学问题的最小阶梯：

| Variant | Structure | Scientific question |
|---|---|---|
| A1 | L3 temporal modeling, no explicit trajectory alignment | 仅扩大时间感受野是否已经足够？ |
| A2 | A1 + cross-time/cross-frequency correspondence + trajectory alignment | “同一条线去了哪里”的显式对齐是否必要？ |
| A3 | A2 + compact trajectory memory + Restore-L3 | 对齐之后，轨迹级全局一致性是否仍提供额外价值？ |
| A4 | A3 + Restore-L2 | 是否必须把 global context 继续恢复到更高分辨率？ |
| A5 | A4 + thin-line decoder refinement | decoder refinement 是否决定 Local-Global 主故事？ |

当前设计结论：

- A1 已完成 blind-temporal control 的职责，不做正式多种子重跑；
- A2 是 trajectory correspondence 的最小结构；
- A3 是当前最小 Local→Trajectory→Global→Local 闭环，也是正式确认的核心候选；
- A4 在严格终点出现 H0 FAR 崩溃，不进入正式 cohort；
- A5 属 decoder refinement，不决定本文核心建模命题，不进入正式 cohort。

## 5. Critical experiments only

论文只需要三条主证据链，不为了表格完整度扩展结构或超参数搜索。

### E1 — Is trajectory alignment necessary?

**Comparison:** A1 vs A2，复用已有统一筛查/严格终点证据，不新增三种子训练。

**Claim supported:** 固定 frequency-bin 的 temporal modeling 不足以处理真实线谱漂移；显式跨时间、跨频率 correspondence/alignment 有必要。

### E2 — Is trajectory-level global evidence necessary after alignment?

**Comparison:** A2 vs A3，P4 protocol，model seeds `6/42/7777`。

这是整篇方法最关键的因果实验：A3 相对 A2 只增加 compact trajectory memory + minimal Restore-L3，因此 same-seed `A3-A2` 直接回答全局轨迹证据是否值得保留。

### E3 — Does the final modeling route improve the actual detector family?

**Comparison:** `FreqLineNetV3-current` / `BiEGPGLGNetLite-current` / `TrajLG-final`，统一 P4、三个 seeds、统一 evaluator。

TrajLG-final 直接复用 E2 winner 的三个正式 runs，不重复训练。

### E4 — Where does global evidence help? (analysis only, no new training)

仅在现有 metadata 可靠时，对正式 validation population 做固定规则的子集分析：

- stable/easy local-visible；
- weak / low-SNR；
- drift；
- interrupted / reappearance（仅当标签语义可靠）；
- H0。

主要看 `A3-A2` 是否在 local evidence 弱或轨迹不完整条件下更明显。若 metadata 不足，不重新造数据、不补训练；可退化为已有 per-SNR + 少量固定 qualitative cases。

E4 只用于解释机制，不参与模型选择。

## 6. Formal cohort identity

正式运行共用：

- semantic-v3 manifest + data seed `20260724`；
- P4 27-epoch curriculum；
- model seeds `[6,42,7777]`；
- frozen optimizer/data lifecycle；
- one evaluator/threshold/post-processing policy；
- frozen cohort code identity；
- collision-safe run directory and provenance artifacts。

同一 cohort 内不改变以上身份。基础设施失败或用户中断可以按 **same identity + last.ckpt** 恢复；模型结果差不能成为修改协议、补 epoch 或单独重跑某 seed 的理由。

## 7. Minimal gates

本任务只保留两个科学门禁和一个执行完整性检查。

### G0 — Cohort integrity (execution check, not a performance gate)

A2/A3 六个已中断 runs 必须从各自 `last.ckpt` **同身份续训**，保持 variant、model seed、data seed、manifest、optimizer state、P4 curriculum state、evaluator identity 不变，补齐至严格 27 epochs。

如果 checkpoint/optimizer/curriculum identity 无法可靠恢复，则该 run 不能混入原 cohort，应记录 incident 后用同一冻结身份重跑；不得静默更改协议。

### G1 — Final structure gate: A3 or A2

Primary：Exact F1 的 three-seed paired evidence（same-seed delta + mean/std）。

Supporting：robust/per-SNR、±2bin gap、H0 FAR。

判定：

- A3 在三种子总体保持对 A2 的正向价值，且不存在系统性的 robust/H0 退化 → `TrajLG-final=A3`；
- 否则 → `TrajLG-final=A2`。

不设置逐指标阈值，不因某个单 seed 波动继续扩展 A4/A5/DSwin。

### G2 — Claim-strength gate: runtime restoration or representation shaping

最终三个 TrajLG checkpoints 上复核运行时 No-Alignment / No-Memory / No-Restore probes：

- 若关闭相关模块后跨 seed 都出现可重复的输出/Exact F1 变化，可按实际幅度描述 runtime global-to-local restoration；
- 若 ablation invariance 持续，则只表述为 **trajectory-consistent representation shaping / local-global co-adaptation during joint optimization**，不得声称运行时主动“找回缺失线谱”。

G2 只约束论文 claim 强度，不重新选择模型、不触发新训练。

## 8. Metrics and interpretation

### Primary

- Exact precision / recall / F1；
- per-seed、mean/std、same-seed delta。

### Supporting

- ±2bin F1 / exact-to-tolerant gap：区分“检测到但位置偏”与真正精确定位提升；
- robust/per-SNR：检查收益是否跨难度保持；
- H0 sample FAR：约束全局过度补线；
- 参数量、统一硬件 latency/throughput：说明代价。

不新增 topology/line-width/超参数 sweep 作为必须门禁。若已有可靠实现，可作为补充结果，但不得阻塞主实验。

## 9. Paper-facing story

最终方法章节按三个矛盾递进，而不是按代码文件排列：

1. **Local evidence is precise but fragile**：高分辨率 ridge representation 保留精确频率位置，但弱 SNR、漂移和衰落下局部观测会失效；
2. **Aligned local evidence is still insufficient for persistent-line reasoning**：在 L3 显式建立跨时间、跨频率 correspondence，回答“同一条线去了哪里”，随后以 compact trajectory tokens 聚合长程一致性；
3. **Global evidence is coarse and must selectively restore local detail**：用 relation gate 依据局部证据、不确定性、局部—全局一致性和邻域支持，将全局轨迹信息有界地回写 L3，而不是直接生成细线。

若 A3 胜出，最终主链：

```text
Local Ridge Evidence
→ Trajectory Correspondence / Alignment
→ Compact Trajectory-level Global Evidence
→ Relation-Gated Restore-L3
→ Simple Decoder
```

若 A3 未通过，则故事收敛为 A2：Local Ridge Evidence + Trajectory Alignment。不得为了保留预设故事继续堆模块。

## 10. Explicitly deferred / out of scope

- A4/A5 正式多种子复核；
- A3+ThinDecoder 临时变体；
- DSwin / deformable fractional sampling；
- memory token/head/layer/lag 等超参数 sweep；
- loss redesign；
- dataset regeneration；
- outcome-driven epoch extension；
- 为了“证明模块”而新增不改变核心命题的门禁。

DSwin/deformable sampling 仅作为后续 trajectory correspondence 的连续采样升级单独立项，不进入本 formal cohort。
