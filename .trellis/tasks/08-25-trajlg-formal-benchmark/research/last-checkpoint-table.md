# F0 严格 last-epoch 对照表（2026-08-26）

评估身份：unified-eval-v1，threshold=0.5，`--no-widths`（与原筛查完全一致）；
人口 anchor=3000 / robust=600 / H0=600；数据 manifest 前缀 367b13。

- `best_anchor`：训练期旧指标 `val_anchor_f1` 选出的 checkpoint，各 rung 所在 epoch 不同
  （B0=e0, A1=e3, A2=e1, A3=e3, A4=e3）。历史表见
  `../../08-25-trajlg-structure-screening/research/P1_endpoint_table.md`，未改动。
- `last_epoch`：严格第 5 轮终点 checkpoint（epoch index=4），五个 rung 的
  global_step 全部为 6750。工件：各 run `eval/last/`（独立目录，未覆盖 best_anchor）。

## Exact F1（overall，主终点）

| Rung | best_anchor | last_epoch | 差（last−best） |
|---|---:|---:|---:|
| B0 | 0.5123 | 0.3973 | −11.50 |
| A1 | 0.4900 | 0.4682 | −2.18 |
| A2 | 0.5441 | 0.4875 | −5.66 |
| A3 | **0.6194** | 0.5293 | −9.01 |
| A4 | 0.6113 | **0.5827** | −2.86 |

注意：严格终点下 A4 (0.5827) 反超 A3 (0.5293)，与 best_anchor 排序相反。

## 支持指标（last_epoch）

| Rung | precision | recall | ±2bin F1 | 精确↔容差落差(点) | robust F1 | anchor split F1 | H0 FAR (n=600) | H0 mean max-prob |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.3622 | 0.4400 | 0.8662 | 46.89 | **0.4305** | 0.3917 | **0.0750** | 0.330 |
| A1 | 0.3849 | 0.5975 | 0.8919 | 42.38 | 0.4815 | 0.4676 | 0.7450 | 0.604 |
| A2 | 0.4277 | 0.5666 | 0.8924 | 40.50 | 0.4401 | 0.4954 | 0.0867 | 0.362 |
| A3 | **0.5214** | 0.5374 | 0.7915 | 26.23 | 0.4171 | 0.5493 | 0.0833 | 0.354 |
| A4 | 0.4547 | **0.8110** | 0.8696 | 28.69 | 0.4667 | 0.6036 | 0.7283 | 0.608 |

A1/A4 在严格终点出现大量高置信纯噪样本误报（any-detection 计数 447/600 与 437/600，
mean max-prob ≈0.61）；原始计数见 `last-checkpoint-results.json`。

## 相邻差分对照（主焦点 A3−A2、A4−A3）

Exact F1 delta（点）：

| 对比 | best_anchor | last_epoch | 方向是否一致 |
|---|---:|---:|---|
| A2 − A1（轨迹对齐价值） | +5.41 | +1.93 | 一致（正） |
| A3 − A2（Memory+Restore-L3） | +7.53 | +4.18 | 一致（正） |
| A4 − A3（Restore-L2 停止依据） | **−0.81** | **+5.34** | **反转** |

H0 sample FAR delta（点，负=改善）：

| 对比 | best_anchor | last_epoch |
|---|---:|---:|
| A3 − A2 | 0.00 | −0.33 |
| A4 − A3 | −1.50 | **+64.50** |

robust F1 delta（点）：A3−A2 = +0.12 / −2.31；A4−A3 = +0.12 / +4.96（best/last）。

## 训练期曲线交叉验证（TensorBoard 标量，任务级旧指标）

- A3 `val_anchor_f1`: e3=0.6829 → e4=0.5814（终点回落）；`val_robust_f1`: 0.4041→0.3707。
- A4 `val_anchor_f1`: e3=0.6497 → e4=0.6221（基本保持）；`val_robust_f1`: 0.3774→0.4710（上升）。
- 训练期面板不含任何 H0 指标，因此 A4 终点的高误报行为只在本统一重评中可见。
