# Implementation Plan — TrajLG Structure-Validation Program

## Current Status

- [x] TrajLG 构造期变体与边界语义修复完成；
- [x] 统一 evaluator / adapter / protocol state machine / runner 完成并通过 smoke；
- [x] B0 旧训练管线事故已修复并重跑；
- [x] P1 B0/A1/A2/A4 四行完成；
- [x] A3 补跑完成，A3 被记录为 screening survivor；
- [x] A3/A4 inference mechanism probes 完成并记录“推断消融不敏感”警告；
- [ ] 进入正式 benchmark 前的证据对齐与最终结构确认。

## Execution Order

### Step 1 — Re-evaluate the strict five-epoch endpoint

目的：消除当前 `best_anchor` checkpoint 选择方式与预注册“5 轮终点”之间的差异，不增加训练成本。

执行：

- [ ] 定位 B0/A1/A2/A3/A4 每个 P1 run 的第 5 轮/last checkpoint；
- [ ] 使用当前统一 evaluator、同一 validation population、threshold=0.5 重评；
- [ ] 输出 `last_checkpoint_table.md/json`，与现有 `P1_endpoint_table.md` 并列，不覆盖旧文件；
- [ ] 对比 `A2-A1`、`A3-A2`、`A4-A3` 的方向是否与当前 best-anchor 结论一致；
- [ ] 将 survivor 结论和原因写入父任务 `research/` 及 formal-benchmark preflight 记录。

**关键门禁 1**：只有当 last-checkpoint 结果实质推翻 `A3-A2 > 0` 或 `A4-A3 <= 0` 时才暂停并重选 survivor；否则直接冻结 A3，不新增补跑。

### Step 2 — Freeze the formal evidence contract

目的：正式训练开始后不再改变会影响模型比较含义的规则。

执行：

- [ ] 固定 semantic-v3 manifest/hash、data seed `20260724`；
- [ ] 固定 P4：`-20/-22/-24/-26/-28 dB × 3 epochs + mixed[-28,-19] × 12 epochs`；
- [ ] 固定 model seeds `[6,42,7777]`；
- [ ] 固定 primary threshold 与统一 evaluator version；
- [ ] 确认现有验证数据能否直接提供 SNR/track metadata；能提供则接入，不可靠则明确标记 unavailable，不重新生成数据；
- [ ] 为 A2/A3 dry-resolve 三个 seed，确认同一数据/训练/evaluator 身份。

这一阶段不额外设置性能门禁，只冻结正式比较所需身份。

### Step 3 — Core structure confirmation: A2 vs A3

目的：确认论文核心局部—全局结构，而不是重复完整阶梯。

执行六个正式训练：

- [ ] A2 seed 6；
- [ ] A2 seed 42；
- [ ] A2 seed 7777；
- [ ] A3 seed 6；
- [ ] A3 seed 42；
- [ ] A3 seed 7777。

每个 run：

- 使用同一 27-epoch P4 curriculum；
- 保存 config/protocol/data/code/checkpoint provenance；
- 用统一 evaluator 评估 Exact F1、±2bin F1、robust/per-SNR 与 H0 FAR；
- 保存基础效率结果；
- 不根据中途结果改单独模型的 loss、epoch、阈值或 curriculum。

汇总：

- [ ] 每 seed 给出 `A3-A2` same-seed delta；
- [ ] 给出 mean/std；
- [ ] 单独列 robust/per-SNR 与 H0，判断收益是否只存在于 anchor；
- [ ] 记录 Exact-vs-tolerant gap，观察定位变化。

**关键门禁 2**：A3 在三种子总体上保持对 A2 的正向价值，且没有系统性 robust/H0 恶化，则最终结构冻结为 A3；否则最终结构回退 A2。这里不因为某个单独辅助指标波动开启新的 architecture branch。

### Step 4 — Final external baseline benchmark

在 Step 3 冻结最终 TrajLG 后，只新增当前 baseline 的正式训练：

- [ ] FreqLineNetV3 seed 6 / 42 / 7777；
- [ ] BiEGPGLGNetLite(B0) seed 6 / 42 / 7777。

最终 TrajLG 直接复用 Step 3 的三个正式结果，不重复训练。

输出三模型正式表：

- Exact / tolerant；
- robust / per-SNR；
- H0 FAR；
- 参数量与统一硬件效率；
- mean/std 与 same-seed TrajLG-vs-baseline delta。

历史 `0.9303` 单独放在 historical-reference 区，不和当前 cohort 混算。

### Step 5 — Mechanism and qualitative analysis

不新增训练：

- [ ] 对最终 TrajLG 三个正式 checkpoint 重复适用的 inference probes；
- [ ] 记录关闭 alignment/Memory/Restore 后的输出与 Exact F1 变化；
- [ ] 若三个 seed 仍普遍消融不敏感，最终论文采用“training-time co-adaptation / trajectory-consistent representation shaping”的机制表述；
- [ ] 若验证 metadata 可靠，从固定验证集中挑少量稳定线、漂移线、弱线/重现、H0 案例做可视化；
- [ ] 不在 fully invalid occlusion 像素上宣称恢复能力。

### Step 6 — Final parent synthesis

- [ ] 在父任务 `research/` 写最终 evidence summary；
- [ ] 给出最终模型结构图对应的模块保留/删除理由；
- [ ] 给出论文故事：出发点 → 现有缺点 → L3 轨迹桥梁 → compact global context → L3 selective restore → 实验验证；
- [ ] 区分“性能证据”“机制证据”“尚未证明的主张”；
- [ ] 只有在当前核心模型定稿后，才决定是否新开 DSwin/deformable alignment 任务。

## Experiment Budget Kept Intentionally Small

当前正式阶段只新增必要训练：

- A2/A3：6 runs，用于核心结构选择；
- FreqLine/B0：6 runs，用于最终外部对比；
- 最终 TrajLG 复用 A2/A3 中的 winner 三个 runs。

不重新训练 A1/A4/A5，不为补完整消融表增加额外结构。

## Rollback / Stop Policy

只有两种情况停止当前执行顺序：

1. Step 1 的严格 endpoint 重评推翻当前 survivor；
2. Step 3 多种子正式结构确认表明 A3 不稳定优于 A2。

第一种情况重新选择 A2/A3 survivor；第二种情况回退 A2。两者都不自动触发新的大规模架构搜索。
