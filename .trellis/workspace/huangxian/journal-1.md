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
