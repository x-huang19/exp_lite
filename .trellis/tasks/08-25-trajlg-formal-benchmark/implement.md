# Implementation Plan — TrajLG Formal Benchmark and Final Model Selection

## Execution Principle

严格按照：

```text
恢复正式 cohort 完整性
→ 完成 A2/A3 核心结构确认
→ 冻结 TrajLG-final
→ 训练 current-code baselines
→ 汇总正式主表
→ 做无新增训练的机制/叙事验证
```

推进。

每一步只解决一个会改变最终模型选择或论文 claim 强度的问题。不为表格完整度增加无必要训练，不在正式 cohort 中继续搜索 A4/A5/DSwin/loss/hyperparameter。

当前最优先执行点不是新设计，而是：**从六个已保留的 A2/A3 `last.ckpt` same-identity resume，补齐 P4 27 epochs。**

---

## Phase F0 — Existing Checkpoint Reconciliation

### F0.1 Locate checkpoints

- [x] 列出 `runs/trajlg/P1_{B0,A1,A2,A3,A4}_seed7777/` 的 `best_anchor` 与 last/epoch-4 checkpoint；
- [x] 核对 `config_final.yaml`、variant identity、data seed、semantic-v3 manifest/hash；
- [x] 不修改历史 `eval/best_anchor/` 工件。

### F0.2 Unified last-epoch evaluation

- [x] 使用 `scripts/trajlg_evaluate_checkpoint.py` 统一评估五个 last checkpoint；
- [x] 使用相同 anchor/robust/H0 population 与 threshold=0.5；
- [x] 保存独立 `eval/last/`；
- [x] 生成 `research/last-checkpoint-table.md` 与 machine-readable JSON。

### F0.3 Survivor confirmation

- [x] 并列 best-anchor 与 strict last-epoch；
- [x] 检查 `A3-A2` 与 `A4-A3` 方向；
- [x] 结果：A3−A2 保持正向；A4 虽 Exact 反转，但 H0 FAR 严重恶化，survivor 维持 A3；
- [x] 正式矩阵维持仅 A2/A3。

**Scientific role of F0:** 只消除 checkpoint-selection 歧义，不形成新的论文主实验。

---

## Phase F1 — Freeze Formal A2/A3 Cohort

### F1.1 Frozen identity

- [x] protocol=`P4`；
- [x] model seeds=`6,42,7777`；
- [x] data seed=`20260724`；
- [x] 27 epochs=`[-20,-22,-24,-26,-28] × 3 + mixed[-28,-19] × 12`；
- [x] optimizer、batch/data pipeline、validation population 冻结；
- [x] evaluator、threshold、post-processing 冻结；
- [x] cohort code commit=`2e06808`；
- [x] run provenance 已登记。

### F1.2 Dry resolve / audit

- [x] A2 seeds 6/42/7777；
- [x] A3 seeds 6/42/7777；
- [x] manifest/variant/model seed/data seed/protocol/evaluator identity 检查通过。

这里只检查可比性身份，不增加结果导向 launch gate。

---

## Phase F2 — Resume and Complete A2/A3 Formal Training

### F2.0 Current incident state

2026-08-26 用户指令停止全部训练：

- A2×3 中断于 epoch 16 左右，已进入 mixed 阶段；
- A3×3 中断于 epoch 13 左右，位于 `-28 dB` 阶段；
- 六个 `last.ckpt`、optimizer state、run config、audit、launch log 均保留；
- 当前中断 checkpoint **不是** 正式 P4 endpoint，不得用于最终 G1 判定。

详见 `research/F2-interruption-record.md`。

### F2.1 G0 — Resume integrity check

在恢复任何训练前，仅核对会影响 cohort 身份和课程连续性的项目：

- [x] run path 与 variant 对应正确；
- [x] model seed / data seed 与冻结协议一致；
- [x] semantic-v3 manifest/hash 一致；
- [x] `last.ckpt` 可加载，optimizer state 存在；
- [x] restored `current_epoch/global_step` 与中断记录一致；
- [x] curriculum callback/state 能从 restored epoch 进入正确阶段；
- [x] code/evaluator identity 与冻结 P4 cohort 一致。

**G0 判定：**

- 全部可可靠恢复 → same-identity resume；
- 任一关键状态无法恢复 → 不拼接不完整 run，记录 incident，并使用完全相同 frozen identity 重跑该 run；
- 禁止因为结果差或曲线慢而改协议、补 epoch、改单独 seed。

### F2.2 Resume order

优先按 same-seed pair 恢复，便于后续 paired delta：

1. [x] A2-seed6 + A3-seed6；
2. [x] A2-seed42 + A3-seed42；
3. [x] A2-seed7777 + A3-seed7777。

允许按可用 GPU 并行，但不得修改每个 run 的 identity。

### F2.3 Runtime handling

每个 run：

- [x] resume 后只做一次启动健康检查：checkpoint 加载、epoch/global_step、当前 curriculum stage、loss finite、显存/进程正常；
- [ ] 健康后后台持续训练，不高频轮询，不根据中间指标干预；
- [ ] 训练到严格 epoch 27；
- [ ] 保存 last/final checkpoint 与已有 raw count/eval artifacts；
- [ ] 若基础设施异常，记录 incident，按 frozen identity 恢复；
- [ ] 若只是模型表现差，不停止、不修改。

### F2.4 Formal evaluation after completion

六个 run 全部完成后，统一产出：

- [ ] Exact precision / recall / F1；
- [ ] ±2bin F1 与 exact-to-tolerant gap；
- [ ] robust F1 / per-SNR；
- [ ] H0 sample FAR；
- [ ] 参数量与统一硬件 latency/throughput；
- [ ] raw counts 与 evaluator provenance。

---

## Phase F3 — Critical Experiment E2: Decide A2 vs A3

这是本文最关键的结构因果实验。

### F3.1 Required tables

- [ ] A2/A3 per-seed formal table；
- [ ] `A3-A2` same-seed delta table；
- [ ] mean/std；
- [ ] robust/per-SNR/H0 supporting table；
- [ ] Exact-vs-tolerant gap table。

### F3.2 G1 — Final structure gate

Primary：Exact F1 的 three-seed paired evidence。

Supporting：robust/per-SNR、±2bin gap、H0 FAR。

判定：

- A3 在三种子总体保持对 A2 的正向价值，且不存在系统性的 robust/H0 退化 → `TrajLG-final=A3`；
- 否则 → `TrajLG-final=A2`。

G1 不设置机械的逐指标数值阈值；重点看方向是否跨 seed 稳定、是否存在明显系统性代价。

### F3.3 Freeze after G1

- [ ] 写明最终 `TrajLG-final=A2` 或 `A3`；
- [ ] 冻结结构；
- [ ] 不继续 A4/A5；
- [ ] 不引入 DSwin/deformable sampling；
- [ ] 不改 loss；
- [ ] 不根据结果补 epoch。

---

## Phase F4 — Critical Experiment E3: Current-code Baseline Benchmark

最终 TrajLG 的三个正式 seeds 直接复用 F2 winner，不重复训练。

新增 baseline：

- [ ] `FreqLineNetV3-current` seed 6；
- [ ] `FreqLineNetV3-current` seed 42；
- [ ] `FreqLineNetV3-current` seed 7777；
- [ ] `BiEGPGLGNetLite-current` seed 6；
- [ ] `BiEGPGLGNetLite-current` seed 42；
- [ ] `BiEGPGLGNetLite-current` seed 7777。

统一：

- P4 data identity；
- model seeds；
- validation population；
- threshold/post-processing；
- evaluator；
- hardware efficiency measurement protocol。

若某模型需要 family-specific construction adapter，只允许修改模型构造必需字段，不改变训练难度或评价规则。

---

## Phase F5 — Final Benchmark Report

### F5.1 Main model-family table

三模型 × 三 seeds：

- `FreqLineNetV3-current`；
- `BiEGPGLGNetLite-current`；
- `TrajLG-final`。

报告：

- Exact precision/recall/F1；
- mean/std；
- same-seed TrajLG-vs-B0 / TrajLG-vs-FreqLine delta；
- ±2bin F1 / gap；
- robust/per-SNR；
- H0 FAR；
- params；
- unified latency/throughput。

### F5.2 Historical context

- [ ] 旧 FreqLine `val_line_f1=0.9303` 只放在 historical-reference 区域；
- [ ] 明确其 protocol/data/evaluator 身份不同；
- [ ] 不进入 current-code mean/std 或 paired delta。

---

## Phase F6 — Critical Evidence E1/E4 and Mechanism Validation

全部基于现有 checkpoint / validation data，**不新增训练**。

### F6.1 E1 — Trajectory alignment necessity

- [ ] 从已有统一 screening / strict endpoint 工件抽取 A1 vs A2；
- [ ] 明确 A1=blind L3 temporal control，A2=explicit cross-time/cross-frequency alignment；
- [ ] 只用于支持“trajectory correspondence/alignment 必要”，不把 A1 重新加入正式 cohort。

### F6.2 E4 — Where does global trajectory evidence help?

若现有 metadata 可靠：

- [ ] 固定规则拆分 stable/easy、weak/low-SNR、drift、interrupted/reappearance、H0；
- [ ] 比较 A2 vs A3，重点记录 `A3-A2`；
- [ ] 检查 global evidence 的收益是否集中在 local evidence 弱、漂移或短时缺失场景；
- [ ] 不用这些子集重新选择模型。

若 metadata 不可靠：

- [ ] 不重新生成数据；
- [ ] 使用 per-SNR formal metrics + 少量固定 qualitative examples 替代；
- [ ] 在文档中显式记录该限制。

### F6.3 G2 — Claim-strength gate

对 `TrajLG-final` seed 6/42/7777 运行适用的 inference probes：

- [ ] No-Alignment；
- [ ] No-Memory；
- [ ] No-Restore；
- [ ] 汇总 Exact F1 与输出变化；
- [ ] 判断 ablation dependence / invariance 是否跨 seed 可重复。

判定：

- 若关闭模块后跨 seed 均有可重复变化 → 可按实际幅度表述 runtime global-to-local restoration；
- 若 inference ablation invariance 持续 → 机制表述收敛为 `trajectory-consistent representation shaping / local-global co-adaptation`；
- 不得在缺乏证据时声称 runtime 主动“找回缺失线谱”。

### F6.4 Qualitative cases

按固定规则选少量案例：

- stable line；
- drift line；
- weak / low-SNR；
- interrupted/reappearance（仅 metadata 可靠时）；
- H0。

用于展示：

```text
input
→ local evidence
→ trajectory/global evidence or diagnostics
→ restored/final prediction
```

案例只解释机制，不用于重新挑选模型。

---

## Phase F7 — Paper-facing Handoff

- [ ] 写 `research/formal-benchmark-summary.md`；
- [ ] 写 artifact index；
- [ ] 更新 `research/paper-story-and-critical-evidence.md` 的最终结果段；
- [ ] 明确最终结构 A2/A3；
- [ ] 为每个保留模块写“科学问题 → 模块 → 关键实验 → 证据”；
- [ ] 为 A4/A5/DSwin 写清楚为什么不进入本任务；
- [ ] 明确 G2 对机制 claim 的约束；
- [ ] handoff 到父任务 `08-25-trajlg-structure-validation`。

最终论文叙事固定为三个递进问题：

1. **Local evidence is precise but fragile**；
2. **Trajectory correspondence answers where the same line moved**；
3. **Trajectory-level global evidence selectively restores uncertain local evidence**。

术语约束：使用 `trajectory-level existence evidence` / `global trajectory-consistency evidence`，不写不存在的独立 `global existence prediction head`。

---

## Minimal Gates Summary

本任务只有：

1. **G0 Cohort integrity**：中断 run 是否能 same-identity resume；
2. **G1 Final structure**：A3 是否在正式三种子下值得相对 A2 保留；
3. **G2 Claim strength**：inference probe 证据允许多强的 runtime restoration 叙述。

其中 G0 是执行完整性检查，G2 只约束论文 claim；真正决定结构的性能门禁只有 G1。

---

## Explicitly Not Run

- A1 三种子正式训练；
- A4 三种子；
- A5a/A5b；
- A3+ThinDecoder 临时变体；
- DSwin / deformable fractional offset；
- memory token/head/layer/lag sweep；
- loss/hyperparameter sweep；
- dataset regeneration；
- outcome-driven epoch extensions；
- 因中间曲线好坏选择性停止或只重跑表现差的 seed。
