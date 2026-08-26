# Implementation Plan — TrajLG Formal Benchmark and Final Model Selection

## Execution Principle

执行顺序严格按照“先消除已有证据歧义 -> 再确认核心结构 -> 最后做外部基线比较”推进。每一步只解决一个会改变最终模型选择的问题，不为表格完整度增加无必要训练。

## Phase F0 — Existing Checkpoint Reconciliation

### F0.1 Locate checkpoints

- [ ] 列出 `runs/trajlg/P1_{B0,A1,A2,A3,A4}_seed7777/` 的 `best_anchor` 与 last/epoch-4 checkpoint；
- [ ] 核对每个 run 的 `config_final.yaml`、variant identity、data seed、semantic-v3 manifest/hash；
- [ ] 不修改历史 `eval/best_anchor/` 工件。

### F0.2 Unified last-epoch evaluation

- [ ] 用 `scripts/trajlg_evaluate_checkpoint.py` 或同一统一 evaluator 路径评估五个 last checkpoint；
- [ ] 使用相同 anchor/robust/H0 population、threshold=0.5；
- [ ] 保存到独立目录，例如 `eval/last_epoch/`；
- [ ] 生成 `research/last_checkpoint_table.md` 与 machine-readable JSON。

### F0.3 Survivor confirmation

- [ ] 并列报告 best-anchor 与 last-epoch 的 A2/A3/A4；
- [ ] 只检查 `A3-A2` 与 `A4-A3` 是否发生方向反转。

**Gate F0**：若当前 A3 survivor 没被实质推翻，记录 `formal_survivor=A3`；若被推翻，只在 A2/A3/A4 现有候选中重选，不新增结构或训练。

## Phase F1 — Register A2/A3 Formal Cohort

### F1.1 Freeze protocol

- [ ] protocol=`P4`；
- [ ] model seeds=`6,42,7777`；
- [ ] data seed=`20260724`；
- [ ] 27 epochs=`[-20,-22,-24,-26,-28] × 3 + mixed[-28,-19] × 12`；
- [ ] 固定 optimizer、batch/data pipeline、validation population；
- [ ] 固定 evaluator version、threshold 与 post-processing；
- [ ] 固定 cohort code commit 与环境信息。

### F1.2 Dry resolve/audit

依次 dry-resolve：

- [ ] A2 seed 6 / 42 / 7777；
- [ ] A3 seed 6 / 42 / 7777。

检查项只包括会影响可比性的身份：variant、model seed、data seed、manifest hash、protocol total epochs、evaluator identity。不要增加与模型结论无关的额外 launch gate。

## Phase F2 — Train A2/A3

建议按 seed 成对启动，便于后续 same-seed delta：

1. [ ] A2-seed6 + A3-seed6；
2. [ ] A2-seed42 + A3-seed42；
3. [ ] A2-seed7777 + A3-seed7777。

每个 run：

- [ ] 记录 resolved config / git state / manifest / seed / stage trace；
- [ ] 训练 27 epochs，不根据中途曲线改变预算；
- [ ] 保存正式 checkpoint 与 raw count artifacts；
- [ ] 统一评估 Exact、±2bin、robust/per-SNR、H0；
- [ ] 记录参数量与同一硬件下效率。

## Phase F3 — Decide Final TrajLG Structure

生成：

- [ ] A2/A3 per-seed table；
- [ ] `A3-A2` same-seed delta table；
- [ ] mean/std；
- [ ] robust/per-SNR/H0 supporting table；
- [ ] Exact-vs-tolerant gap table。

**Gate F1/F3**：

- A3 总体保持正向且没有系统性 robust/H0 退化 -> `TrajLG-final=A3`；
- 否则 -> `TrajLG-final=A2`。

决策后冻结结构。不要继续 A4/A5，也不要在这里引入 DSwin、改 loss 或补 epoch。

## Phase F4 — Train Current Baselines

最终 TrajLG 已经有三个正式 seed，不重复训练。

新增：

- [ ] FreqLineNetV3-current seed 6；
- [ ] FreqLineNetV3-current seed 42；
- [ ] FreqLineNetV3-current seed 7777；
- [ ] BiEGPGLGNetLite-current seed 6；
- [ ] BiEGPGLGNetLite-current seed 42；
- [ ] BiEGPGLGNetLite-current seed 7777。

使用与 F2 相同的数据身份、P4 protocol、验证 population 和统一 evaluator。若某模型需要 family-specific construction adapter，只允许改变模型构造所必需的字段，不改变训练难度或评价规则。

## Phase F5 — Final Benchmark Report

### F5.1 Main table

三模型 × 三 seed：

- FreqLineNetV3-current；
- BiEGPGLGNetLite-current；
- TrajLG-final。

报告：

- Exact precision/recall/F1；
- ±2bin F1 / gap；
- robust F1 / per-SNR；
- H0 FAR；
- mean/std；
- same-seed TrajLG-vs-B0、TrajLG-vs-FreqLine delta；
- 参数量、统一硬件 latency/throughput。

### F5.2 Historical context

- [ ] 将旧 FreqLine `0.9303` 只放入独立 historical-reference section；
- [ ] 明确它与当前 semantic-v3/evaluator/protocol 不同，不进入正式统计。

## Phase F6 — Mechanism Probes and Qualitative Evidence

不新增训练：

- [ ] 对 TrajLG-final seed 6/42/7777 运行适用 inference probes；
- [ ] 汇总 baseline vs No-Alignment / No-Memory / No-Restore 的 Exact F1 与输出变化；
- [ ] 判断 ablation invariance 是否跨 seed 持续；
- [ ] 若现有 metadata 可靠，按固定规则选少量 stable/drift/weak-or-reappearance/H0 案例；
- [ ] 生成用于父任务/论文讨论的机制说明，不用案例重新选择模型。

## Phase F7 — Handoff to Parent

- [ ] 写 `research/formal-benchmark-summary.md`；
- [ ] 写 artifact index；
- [ ] 明确最终结构是 A2 或 A3；
- [ ] 给每个保留模块写一句“为什么需要”和对应实验依据；
- [ ] 给删除/未继续模块写一句“为什么不保留”；
- [ ] 明确机制限制：runtime retrieval 是否得到证据；
- [ ] 把最终结果交回 `08-25-trajlg-structure-validation` 做论文故事汇总。

## Minimal Gates

本任务只有两个性能相关 gate：

1. F0：严格 5 轮 checkpoint 是否推翻当前 survivor；
2. F3：A3 多种子正式结果是否稳定值得保留。

其余 audit 只用于保证不同模型确实在同一实验身份下运行，不新增结果导向的防御性门禁。

## Explicitly Not Run

- A1 三种子；
- A4 三种子；
- A5a/A5b；
- A3+ThinDecoder 临时变体；
- DSwin/deformable offset；
- loss/hyperparameter sweep；
- outcome-driven epoch extensions。
