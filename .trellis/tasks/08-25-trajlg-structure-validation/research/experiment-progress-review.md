# 实验进展审阅与下一步计划（2026-08-25）

> **过时说明（2026-08-25 晚）**：本文写作时的实验矩阵已被本任务 prd/design 及
> 四个子任务协议取代。白话版现状说明见 `docs/design/trajlg_experiment_explained.md`；
> 实验进展以子任务 implement.md 勾选与提交记录为准。
>
> 本轮会话的审阅结论存档。详细实验矩阵见本任务 `prd.md`；设计原文见 `docs/design/bieg_traj_lg_upgrade_plan.md`。

## 一、当前工作主线认定

当前正在进行的是**线谱检测网络的优化**：以 `BiEGTrajLGNet` 为载体的"局部—全局关系 + 轨迹对齐"架构升级。

证据链：

1. 设计文档《基于局部—全局关系与轨迹对齐的线谱检测网络升级方案》（原 temp/claude_code_update.md，2000 行）以 BiEGPGLGNetLite @6714388 为基线，列出 8 项瓶颈（全局建模仅在 L5≈8Hz/cell 而轨迹变化仅 2–5 Hz、TemporalConvSSM 无法跨频建立漂移关系、中断被抹平、细线被双线性上采样展宽等）。
2. commit `3c52362 feat(traj-lg)` 将方案 §2 框架一次落地：trajectory_correlation / trajectory_aligned_mixer / trajectory_memory / relation_gated_restore / thin_line_decoder 五模块 + config + forward 测试（1781 行）。方案 §18 的 Commit 1–8 计划被合并为该单提交。
3. 当前未提交工作树是该网络的继续迭代：消融开关测试（test_bi_eg_traj_lg_ablation.py）、梯度测试（test_bi_eg_traj_lg_gradients.py）、轨迹相关测试（test_trajectory_correlation.py）及五个 block 的修改——对应方案 §13/§14 的消融准备。
4. 按方案要求 **BiEGPGLGNetLite 必须保留为严格 baseline**（A0），不得删除或覆盖。

## 二、配套仿真演进（网络工作的数据侧）

| 提交 | 内容 |
|---|---|
| `49156f7` feat(line-sim) | stateful tracks + structured negatives |
| `1188d2c` fix(line-sim) | 轨迹变化约束 + 防交叉 |
| `2c5828d` fix(line-sim) | 频率标签/SNR/相位连续性对齐 |
| `789df97` + `6714388` | v3 分支管线定稿：line_sim_v3.yaml、审计脚本、NewSimulationCurriculum |
| 工作树 | visualize_line_track_types.py 大幅扩展（+605 行，轨迹族可视化） |

仿真与网络配套演进：stateful 轨迹 + Markov 可见性 + 结构化 H0 为轨迹建模模块提供可学习监督信号。

## 三、已有实验结果（可引用基线）

| Run | 结果 |
|---|---|
| FreqLineNetV3 formal 三分支（20260722, seed 6） | online_ger: val_line_f1=**0.9303**, LLA=0.8992；offline: **0.8649** |
| BiEGPGLGNetLite / TrajLG | **尚无本地训练结果** —— A0 基线需本轮建立 |

方案 §0.2 沉淀的训练观察：online 动态生成优于早期固定样本；固定 SNR 阶段较早达峰、Mixed 更稳定；gamma 从 0 起步存在全局分支早期抑制风险。

## 四、下一步实验计划（概要）

五阶段矩阵（完整版见 prd.md）：P0 前置（提交工作流、修复 pglg_lite 空转陷阱、GPU 冒烟）→ P1 五轮结构信号（A0/noMemory/Full 同预算对比）→ P2 消融阶梯 A1→A5（逐模块增量）→ P3 推理期 ablation 开关交叉验证 → P4 正式课程（对标 FreqLineNetV3 三分支结果）。
