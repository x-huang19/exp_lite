# 结构筛查正式交接清单（2026-08-25）

## 结论：幸存者 = A3（记忆 + Restore-L3）

| 对比 | Δ精确F1 | 判定 |
|---|---|---|
| A2 − A1 走向对齐 | +5.4 | keep |
| **A3 − A2 记忆+Restore-L3** | **+7.5** | **keep（最大单项贡献）** |
| A4 − A3 Restore-L2 | −0.8 | drop |
| A1 − B0 盲混合 | −2.2 | drop |

A5a/A5b 未启动——其声明前驱 A4 未获晋升（触发门禁：
"only along the eligible predecessor chain"）。按停/回滚规则，
在阶梯中途构造"A3+thin 解码器"类新变体属于架构变更，
需回到 planning，不在本任务内修补。

## 幸存者档案

- 运行目录：`runs/trajlg/P1_A3_seed7777`
- 检查点：`lightning_logs/version_0/checkpoints/best_anchor-epoch=003-val_anchor_f1=0.6829.ckpt`
- 变体身份：experiment_variant=A3，12,312,917 可训练参数
- 终点（统一评估器 unified-eval-v1，阈值 0.5）：精确 F1 0.6194，
  ±2bin 容差 F1 0.8261，H0 虚警 9.83%（n=600）
- 协议身份：P1（固定 −20 dB × 5 轮），模型种子 7777，
  数据种子 20260724，清单哈希前缀 367b13
- 探针结果：见 `eval/probes/probe_summary.md`——基线 0.6521，
  全部单变量消融 ≤±0.2 点（消融不变模式与 A4 一致）

## 移交 formal-benchmark 的建议

P4 正式确认（27 轮 × 种子 [6,42,7777]）建议行：
**B0 / A2 / A3 / A4 四行 × 三种子**——保留 A4 以便在多种子下复核
Restore-L2 的 −0.8 点是否稳定为负；若确认为负，正式版本以 A3 为
最小合格结构。

## 随移交生效的注意事项

1. 消融不变性警告（P1_decision.md）：轨迹模块收益呈训练期效应，
   推断期单变量消融不敏感。P4 各行都应附全量探针作为标准观测量。
2. 配对 bootstrap 需评估器 v2 支持逐样本可加状态；本轮用逐 SNR
   描述性范围替代。
3. 弱可见/重现子集因验证清单元数据缺失记 unavailable；若 P4 需要
   该子集，先扩充验证清单再开跑。
