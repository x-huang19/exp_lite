# Journal - huangxian (Part 1)

> AI development session journal
> Started: 2026-08-25

---



## Session 1: TrajLG F0-F2 实验进展审阅与现场归档

**Date**: 2026-08-28
**Task**: TrajLG F0-F2 实验进展审阅与现场归档
**Branch**: `exp`

### Summary

基于 CodeGraph 审阅 TrajLG 核心网络架构与统一评估器，汇总 F0 门禁对齐（确认 A3 幸存）、F1 协议冻结、F2 多 Seed 训练及中断现场 checkpoint 状态

### Main Changes

- CodeGraph 图谱审阅：遍历 BiEGTrajLGNet 变体构造、TrajectoryCorrelation、TrajectoryAlignedMixer、TrajectoryMemory、RelationGatedRestore 与 UnifiedSegmentationEvaluator
- F0 终点重测对齐：严格第 5 轮下 A3-A2 保持 +4.18 增益，A4 因 H0 FAR 恶化至 72.8% 触发安全护栏排除
- F1/F2 训练与中断归档：多 Seed (6, 42, 7777) A2/A3 共 6 组运行于 epoch 13/16 中断，保留完整 last/best checkpoints 待续训

### Git Commits

| Hash | Message |
|------|---------|
| `86aa1fa` | (see git log) |
| `2e06808` | (see git log) |
| `a217a9e` | (see git log) |
| `59cf367` | (see git log) |
| `1914084` | (see git log) |
| `ded0244` | (see git log) |
| `8c6d2e4` | (see git log) |

### Testing

- [OK] CodeGraph 全局索引与调用链检查 (378 文件, 6082 节点)

### Status

[OK] **Completed**

### Next Steps

- 决定并执行 A2/A3 六组运行的同身份 last.ckpt 续训，补齐至 27 epochs 并产出正式对比表



## Session 2: TrajLG P4 正式多 Seed 课程实验推进与全面进展审阅

**Date**: 2026-08-28
**Task**: TrajLG formal benchmark and final model selection (`08-25-trajlg-formal-benchmark`)
**Branch**: `exp`

### Summary

审阅并记录 TrajLG 结构验证系列任务的全链条实验进展：包括 Phase F0 严格终点重测确认 A3 胜出、Phase F1 完整 27 轮 P4 课程协议冻结、Phase F2 G0 同身份断点核验与多 Seed 恢复、GPU 0-3 优雅终止与断点留存、以及 GPU 4-6 上 A2/A3（Seed 6, 7777）全课程训练完成与统一基准评估数据对齐。

### Main Progress & Key Findings

- **F0 严格第 5 轮终点重测**：A3 对 A2 保持 +4.18 Exact F1 净增益；A4 虽指标反弹但 H0 纯噪误报率严重恶化至 72.83%，触发安全护栏排除，正式 cohort 严格收敛至 A2 vs A3。
- **F1 协议与环境冻结**：锁定 27 epochs 完整课程（5 个单 SNR 阶段共 15 轮 + mixed 阶段 12 轮）、3 组模型种子（6, 42, 7777）、固定数据种子（20260724）与统一评估器 `UnifiedSegmentationEvaluator`。
- **F2 现场与断点恢复**：
  - 全 6 组运行经 G0 核验（Manifest `367b13`、优化器/调度器状态完整）同身份恢复；
  - 因算力调度需要，GPU 0-3 优雅停止 `P4_A2_seed42` (已完 21 轮) 与 `P4_A3_seed42` (已完 17 轮)，断点现场完整保留，待算力就绪随时可 100% 同身份无缝续训；
  - GPU 4-6 上的 4 个核心运行（`P4_A2_seed6`, `P4_A2_seed7777`, `P4_A3_seed6`, `P4_A3_seed7777`）全部顺利训练至严格第 27 轮并产出 final/last checkpoints。
- **正式基准评估 (Phase F2/F3)**：
  - `P4_A2_seed6`: best_anchor F1 = 0.5694 (F1@2bin = 0.9186, H0 FAR = 0.6967); last F1 = 0.4705 (F1@2bin = 0.8891, H0 FAR = 0.6500)
  - `P4_A2_seed7777`: best_anchor F1 = 0.5353 (F1@2bin = 0.8494, H0 FAR = 0.8050); last F1 = 0.5353 (F1@2bin = 0.8494, H0 FAR = 0.8050)
  - `P4_A3_seed7777`: best_anchor F1 = 0.5579 (F1@2bin = 0.8936, H0 FAR = 0.7350); last F1 = 0.5028 (F1@2bin = 0.8743, H0 FAR = 0.8933)
  - `P4_A3_seed6`: best_anchor F1 = 0.4758 (F1@2bin = 0.9146, H0 FAR = 0.6050); last 评估进行中。

### Testing & Verification

- [OK] G0 恢复完整性核验（数据 Manifest 校验码 `367b13` 一致，优化器状态正常）
- [OK] 4 组 P4 运行完成 27 轮全课程训练，checkpoint 均值与损失正常收敛
- [OK] 统一评估管道 `UnifiedSegmentationEvaluator` 正常输出指标与效率报告

### Status

[OK] **In Progress** (Phase F2/F3)

### Next Steps

- 待 GPU 0-3 算力空闲后，同身份续训完成 `P4_A2_seed42` (补 6 轮) 与 `P4_A3_seed42` (补 10 轮)；
- 汇总 3-seed paired delta 主表，执行 G1 结构门禁决策（冻结 TrajLG-final）；
- 统一运行 current-code baseline（FreqLineNetV3 与 BiEGPGLGNetLite）三 Seed 评测，产出最终模型主表。
