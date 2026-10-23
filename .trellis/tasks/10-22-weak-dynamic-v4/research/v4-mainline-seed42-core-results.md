# v4-mainline / A2-S seed42 核心对照实验结果与现象分析

**日期**: 2026-10-23  
**协议**: `V4_MAINLINE`（沿用 P5_H0 匹配预算：27 epochs × 5400 samples/epoch, batch 4, LR 3e-5; SNR -20/-22/-24/-26/-28 各3 epochs，混合12 epochs）  
**对照变体**: 
- `A2` (Baseline): BiEGTrajLGNet 冻结候选结构
- `A2-S`: 引入 signed 滞后对应（$\pm 1, 2, 4, 8$ 帧）、频率偏移（$\pm 3$ bin）、null 联合归一化读取、pre-Drift QKV、hidden=28 的轨迹相关模块及双向对应监督损失（$\lambda_{\text{corr}}=0.1$）
- `HMM`: 传统无监督基线（默认参数，CPU 推理）  
**种子**: Model Seed 42, Data Seed 20260724  
**评测器**: `paired-scene-v1` / `unified-eval-v1`（val 网格校准至背景 FAR $\le 0.001$ 冻结阈值后测试，逐帧一对一容差 2 Hz 匹配）  
**产物路径**: `runs/v4_mainline/`（Provenance Commit: `d81a068` / HEAD）

---

## 1. 核心指标成对对比表 (Seed 42)

| 模型 / 变体 | 运行状态 | 弱段召回 (Weak Recall) | off误补率 (Off FP) | 频率 MAE (Hz) | 未匹配率 (Unmatched) | 强弱邻线错配率 (Mismatch) |
|---|---|---:|---:|---:|---:|---:|
| **HMM** (传统基线) | Complete | 0.1618 | 0.0368 | 0.7098 | 0.8145 | N/A |
| **V4_MAINLINE_A2_seed42** | Complete | 0.2335 | **0.0221** | **0.5573** | **0.7167** | 0.5331 |
| **V4_MAINLINE_A2-S_seed42** | Complete | **0.2445** | 0.0294 | 0.5726 | 0.7197 | **0.5257** |

### 配对增量读数 $\Delta(\text{A2-S} - \text{A2})$

- **弱段召回 (Weak Frame Recall)**: $\mathbf{+0.011029}$（+1.10 个百分点，相对提升约 4.7%）
- **强弱邻线错配率 (Weak-Strong Mismatch)**: $\mathbf{-0.007353}$（-0.74 个百分点，错配有所压制）
- **off 误补率 (Off False Fill Ratio)**: $+0.007353$（+0.74 个百分点，轻微上升，但仍显著低于 HMM 的 3.68%）
- **频率 MAE (Frequency MAE Hz)**: $+0.015296$ Hz（误差微增约 0.015 Hz）
- **未匹配线帧率 (Unmatched Line Frame Ratio)**: $+0.002948$（差异小于 0.3 个百分点）

---

## 2. 核心现象与实验分析

1. **弱信号存续捕获增益**：
   - A2-S 在弱信号段（Weak Frames）上的帧级召回率从 A2 的 23.35% 提升至 24.45%（提升 1.10 pt），较无学习能力的传统 HMM（16.18%）优势明显。
   - 跨时间步的 signed 轨迹关联与 null 归一化在一定程度上帮助网络跨越瞬时能量衰落，维持了线谱身份。
2. **邻线干扰抑制与错配**：
   - 引入轨迹关联后，强弱邻线错配率由 53.31% 微降至 52.57%，表明对应模块有助于抑制因邻近强线引起的频率转移。
3. **off 误补与定位权衡**：
   - A2-S 的 off 误补率相比 A2 有轻度反弹（从 2.21% 升至 2.94%），反映出长时滞后检索在信号完全截止后存在轻微的“惯性虚补”倾向。
   - 频率 MAE 为 0.5726 Hz，相比 A2（0.5573 Hz）差异微弱，均处在 sub-bin 级别（<1 Hz）。

---

## 3. 运行成本与工程特征对比

| 变体 / 指标 | 参数量 (Params) | 前向耗时 (Forward) | 前+反向耗时 (Fwd+Bwd) | 显存峰值 (Peak Memory) | 27轮总训练时间 (Training Time) |
|---|---:|---:|---:|---:|---:|
| **A2** | 11,431,460 | 560.78 ms | 900.56 ms | 3.676 GiB | 31,340 s (~8.7h) |
| **A2-S** | 11,440,047 | 1,937.34 ms | 3,615.91 ms | 3.852 GiB | 63,123 s (~17.5h) |
| **HMM** (CPU) | 0 | N/A | N/A | N/A | 477 s (600 test samples) |

- **显存占用**：A2-S 控制在 3.852 GiB，仅比 A2 增加约 180 MiB，完全兼容单张 A40 / 3090 / 4090 显卡。
- **时间开销**：由于 A2-S 在 8 个 signed lags 上执行双向相关计算与多尺度采样，训练前反向耗时增加至 4.0×，全课程耗时从 8.7 小时增加至 17.5 小时。

---

## 4. 故障归因与工程修复记录

1. **生成器边界重试故障 (Startup-01)**：
   - *现象*: 首次启动在 batch 30 触发 `InvalidSceneError: excursion outside [2,5]` 异常中断。
   - *归因*: v4 新协议生成时漏接了旧管线既有的有界场景重试逻辑。
   - *处置*: 保留 failed_attempts/startup-01 作为可审计记录，修复 deterministic retry 后重新启动主运行。
2. **评测绘图 API 兼容性故障 (Evaluation)**：
   - *现象*: A2-S 跑完 27 轮训练后，在评测保存诊断图时抛出 `TypeError: set_ticks() takes 2 positional arguments but 3 were given`。
   - *归因*: `scripts/v4_mainline_evaluate.py:140` 传入了 `ax.set_xticks(range(8), labels)`，在环境自带的 `matplotlib 3.4.3` 中第二个位置参数被解析为 `minor`。
   - *处置*: 修正为通用的 `ax.set_xticks(...)` + `ax.set_xticklabels(...)`，成功复跑评估并完成数据落盘。

---

## 5. 当前结论与后续步骤

- **阶段性结论**：Seed 42 下 A2-S 初步展现了对弱段召回的正向增益（+1.10 pt），且强弱错配有所降低；但因其训练开销增加约 2 倍，且存在微弱的 off 误补上升，尚需在更多种子下评估统计显著性。
- **下一步推进**：
  1. 按照既定协议推进 `seed 6` 与 `seed 7777` 验证，确认增量方向在多模型种子上的一致性；
  2. 运行 `A2-S-no-corr`（seed 42 无对应损失）控制组消融，分离结构增益与辅助损失增益。
