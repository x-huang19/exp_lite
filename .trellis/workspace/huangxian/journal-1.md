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

[OK] **Completed**

### Next Steps

- 推进 Phase F3/F4 判定与 Phase FP 协议修正探测



## Session 3: P4 六组全量严格终点评估、G1 判定、D1 阈值扫描与 P5_H0 探测启动

**Date**: 2026-08-28
**Task**: TrajLG formal benchmark and adaptive model selection (`08-25-trajlg-formal-benchmark`)
**Branch**: `exp`

### Summary

完成 P4 cohort 全部 6 个 run（A2/A3 × 3 seeds）的严格第 27 轮终点评估，输出完整成对对照主表；执行 Gate G1 结构分类判定为 `G1_CLASS = LOCALIZATION_MISMATCH`；执行 D1 H0 阈值扫描判定为 `PROTOCOL_STATE = P4_H0_PROTOCOL_FAILURE`；按自适应计划注册 `P5_H0` 单因子修正协议并实现 `A3LP` 结构，成功在 GPU 4 启动单 run 探测 `P5_H0 A2 seed42`。

### Main Progress & Key Findings

1. **P4 严格终点成对评估 (Phase F3)**:
   - 全 6 个 run 均已完成严格 27 轮训练并在统一评估器下完成 strict last 评测；
   - A2 Strict-Last Exact F1: Seed 6=`0.4705`, Seed 42=`0.6458`, Seed 7777=`0.5353` (均值 `0.5505 ± 0.0724`)；
   - A3 Strict-Last Exact F1: Seed 6=`0.4141`, Seed 42=`0.6016`, Seed 7777=`0.5028` (均值 `0.5062 ± 0.0766`)；
   - **成对差分 $\Delta(A3 - A2)$**:
     - $\Delta\text{Exact F1} = -4.43 \pm 0.97$ 点（3/3 seeds 均为负）；
     - $\Delta\text{F1@2bin} = +1.03 \pm 1.83$ 点（2/3 seeds 为正：Seed 6 为 $+2.16$, Seed 7777 为 $+2.48$）；
     - $\Delta\text{Gap} = -5.47 \pm 2.02$ 点；
   - **Gate G1 判定**: 满足 G1-B 准则，正式分类为 **`G1_CLASS = LOCALIZATION_MISMATCH`**（轨迹 Memory 提供宽松容差长程增益，但加性恢复损伤窄带精确坐标）。

2. **D1 H0 阈值扫描诊断 (Phase F4)**:
   - A2 / A3 的 3-seed 中位数 H0 FAR 分别为 `0.7383` 和 `0.8667`（均 $>0.50$），触发 D1 阈值扫描；
   - 实现 `scripts/trajlg_threshold_diagnostic.py` 并对 6 组运行执行 0.50~0.70 阈值扫描；
   - 结果表明：抑制 H0 FAR 至 $\le 0.20$ 需提高阈值至 0.70，但此时 Exact F1 剧烈恶化超过 20 点（远超 $\le 0.02$ 容忍度）；
   - **协议判定**: 确认为 **`PROTOCOL_STATE = P4_H0_PROTOCOL_FAILURE`**（非单纯校准偏移，系训练期负样本暴露不足）。

3. **Phase FP 协议修正与 A3LP 结构实现**:
   - 依据自适应执行计划，注册 `P5_H0` 单因子修正协议（唯一变量：`h0_ratio=0.20`, `target_h0_ratio=0.20`）；
   - 在 `src/module/blocks/relation_gated_restore.py` 与 `src/model/BiEGTrajLGNet.py` 中实现 `A3LP`（`local_modulation` 乘性一致性校准分支）；
   - 单元测试全量 129 项通过（`pytest tests/` 100% PASS）；
   - 在 GPU 4 启动单 run 探测 `P5_H0 A2 seed42`（DSH Job ID: `bash-5`），首检显示 `actual_h0_ratio=0.20` 正常加载，损失平稳收敛。

### Next Steps

- 等待 `P5_H0 A2 seed42` 训练与严格评估完成；
- 检查 P5-1 探测门禁：H0 FAR 是否下降 $\ge 50\%$ 且 Exact F1 下降 $\le 0.02$；
- 探测通过后推进 `P5_H0 A3LP seed42` 与后续基线横评。



## Session 4: P5_H0 单因子协议修正探测完成与门禁结果审阅

**Date**: 2026-08-29
**Task**: TrajLG formal benchmark and adaptive model selection (`08-25-trajlg-formal-benchmark`)
**Branch**: `exp`

### Summary

`P5_H0 A2 seed42`（协议单因子修正：`h0_ratio=0.20`）在 GPU 4 顺利完成全 27 轮训练与严格终点评估。结果显示负样本暴露有效压制了虚警率（H0 FAR 从 73.83% 降至 54.50%，绝对下降 19.33 个百分点），且精确指标维持良好（Exact F1 达到 0.6275，降幅仅 0.0183 满足 $\le 0.02$ 保持门禁）；但相对压制比例为 26.18%（未达 $\ge 50\%$ 强门禁）。依据规范在此停止自动推演，提交工件与报告供人工决策。

### Main Progress & Key Findings

1. **`P5_H0 A2 seed42` 终点评测读数**:
   - **Exact F1**: `0.6275`（P4 下为 `0.6458`，$\Delta = -0.0183$，满足 $\le 0.02$ 保持门禁）；
   - **F1@2bin (容差)**: `0.9258`（P4 下为 `0.9159`，提升 $+0.0099$）；
   - **H0 FAR**: `0.5450`（P4 下为 `0.7383`，绝对下降 19.33 点，相对下降 26.18%）；
   - **H0 Max Prob**: `0.5341`（P4 下为 `0.6270`，显著下降 0.0929）。
2. **Gate FP.2 判定**:
   - Exact F1 保持度达标（Drop $\le 0.02$）；
   - H0 FAR 相对下降 26.18%（未达 50% 抑制门禁）。
3. **执行纪律**:
   - 不擅自尝试第三个超参数，记录 `research/FP-p5-h0-probe-results.md` 并交回人工确认后续推进路线。

### Next Steps

- 供用户审阅：决定是否认可 `P5_H0`（0.20 负样本比例）继续推进 `A3LP seed42` 结构验证，或保持 `P4` 直接完成基线横评。

## Session 5: P5_H0 A3LP seed42 核心对比完成，seed42 candidate 锁定 A2

**Date**: 2026-08-29
**Task**: TrajLG formal benchmark and adaptive model selection (`08-25-trajlg-formal-benchmark`)
**Branch**: `exp`

### Summary

按用户路线 A 决策，在 GPU 5 完成 `P5_H0 A3LP seed42`（27 轮全课程 + strict-last 评估）。结果：A3LP（local-modulation 乘性调制）在 P5_H0 下未超越 A2——Exact −1.35 pt、F1@2bin −0.96 pt、Robust −1.65 pt、H0 FAR +5.33 pt，四维全面落后；seed42 candidate 锁定为 **A2**。跨协议对照确认 `h0_ratio=0.20` 协议修正因子是 H0 FAR 的主导杠杆（A3 族 H0 FAR 从 0.8667 降至 0.5983，−26.8 pt）。

### Main Progress & Key Findings

1. **`P5_H0 A3LP seed42` 严格终点读数**（strict last）:
   - Exact F1 = `0.6140`（vs A2 `0.6275`，Δ −1.35 pt）；
   - F1@2bin = `0.9162`（vs A2 `0.9258`，Δ −0.96 pt）；
   - Robust F1 = `0.4918`；H0 FAR = `0.5983`（A2 为 `0.5450`）。
2. **FP.3 结构判定逻辑**（与 G1 相同的 Exact/tolerant 逻辑）:
   - G1-A（A3LP core positive）：ΔExact < 0 → FAIL；
   - G1-B（localization mismatch）：ΔTol2 < 0 → FAIL（P5_H0 下 A3LP 连容差增益都未保留）；
   - **seed42 candidate = A2**。
3. **跨协议因子分析**: P4 A3 seed42 0.6016/0.9004/0.8667 → P5_H0 A3LP seed42 0.6140/0.9162/0.5983：协议修正带来 Exact +1.24 pt、Tol2 +1.58 pt、H0 FAR −26.84 pt，证明 `h0_ratio` 是 H0 虚警的主导杠杆。
4. **进展状态**: GPU4（P5_H0 A2 seed42 已测）、GPU5（P5_H0 A3LP seed42 已测），双卡空闲。

### Next Steps

- GPU4/5 跑 `P5_H0 A2 seed6`（candidate seed6）确认方向一致性；
- seed42/6 同方向即冻结 `TrajLG-final = A2`、`ACTIVE_PROTOCOL = P5_H0`；
- 推进 Phase F6/F7 基线（FREQ、B0）与 F8 论文证据表。


## Session 2: v4 mainline implementation and seed42 formal launch

**Date**: 2026-10-22
**Task**: v4 mainline implementation and seed42 formal launch
**Branch**: `exp`

### Summary

Implemented physical A/B/C/D v4 pairs, split manifests, common per-component evaluator, A2S null reading and single correspondence loss; minimal physics/isolation/fp16 backward checks pass. Preserved batch30 missing-retry startup failure, fixed and relaunched full seed42 on GPU4/5; one no-corr plus shared6/7777 queued. HMM evaluating. CAU and verified real waveform decoder/labels missing. Formal results pending, task intentionally remains in_progress.

### Git Commits

| Hash | Message |
|------|---------|
| `d81a068` | (see git log) |
| `87941f1` | (see git log) |

### Status

[OK] **Completed**


## Session 3: v4 mainline seed42 formal evaluation completion and matched-budget results

**Date**: 2026-10-23
**Task**: v4 mainline seed42 formal evaluation completion and matched-budget results
**Branch**: `exp`

### Summary

Fixed evaluation plot API bug, completed formal test evaluation of V4_MAINLINE_A2-S_seed42 on existing 27-epoch checkpoint, regenerated report with seed 42 matched comparison, and recorded core results.

### Main Changes

- Fixed matplotlib set_xticks API bug in scripts/v4_mainline_evaluate.py
- Evaluated V4_MAINLINE_A2-S_seed42 and produced complete test metrics, validation, cost, and figures
- Consolidated unified_results.json, results.md, and recorded research core results document

### Git Commits

(No commits - planning session)

### Testing

- [OK] Ran pytest on v4 mainline tests and correlation loss (7 passed)

### Status

[OK] **Completed**

### Next Steps

- Proceed with seed 6 / 7777 verification and no-corr control ablation
