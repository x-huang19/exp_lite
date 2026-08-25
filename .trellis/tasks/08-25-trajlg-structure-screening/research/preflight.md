# Preflight Record — TrajLG Structure Screening（2026-08-25）

## 前置任务验收

| 子任务 | 状态 | 关键提交 | 验证 |
|---|---|---|---|
| 08-25-trajlg-semantics-fixes | complete | `b1d96a9 | hx4 100 passed（当时） |
| 08-25-trajlg-evaluation-harness | complete | `a3bee04→dc1582a（主体 d3f7044） | hx4 128 passed |

评估器版本 unified-eval-v1，主阈值 0.5，协议定义冻结于
`src/experiments/trajlg_protocols.py。

## 数据与运行环境

- 数据清单：/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724/dataset_manifest.json
- 实测 sha256 前缀 **367b13**（完整值见 run_artifacts.py 注释），与代码常量一致；
  清单内 generator seed=20260724 与 DATA_SEED 一致；generator_commit=unknown 按契约记录。
- hx4 GPU：8 × Tesla V100S-PCIE-32GB，检查时全部空闲。

## 受控字段差异（resolve ×4，P1）

research/resolve_{B0,A1,A2,A4}_P1.json。差异仅限身份字段
（rung/family/experiment_variant）；data_seed、model_seed(7777)、protocol、
total_epochs(5)、stage_boundaries 四行完全一致 → 无混淆字段。

## 运行目录与决策规则（launch 前登记）

- 运行根：runs/trajlg/<rung>_P1_seed7777_<时间戳>_<随机后缀>/（runner 自动建）。
- P1 决策规则（prd.md §40 原文为准）：仅当①主终点（exact F1 及 ±2bin F1）
  相对前级为正增量，②支持子集（weak-visible/reappearance）不劣化，
  ③配对 bootstrap 区间下 H0 无明确恶化，④机制诊断与所声称机制方向一致，
  才判定 continue；否则该分支 stop 或 inconclusive。
- 五轮终点 + 近期学习曲线斜率统一口径；扩展运行须先登记再启动。
- 分析输入一律来自持久化的可加计数，由 runner summarize 重算并比对日志值。

## 启动方式

每行一条命令（示例 A2）：

    python scripts/trajlg_runner.py audit --rung A2 --protocol P1 --model-seed 7777 \
      --manifest /data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724/dataset_manifest.json
    # audit 通过后，将 train 阶段打印的命令交由启动包装器执行
