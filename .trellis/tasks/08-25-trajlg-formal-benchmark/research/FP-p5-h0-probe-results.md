# Phase FP — P5_H0 Single-Factor Protocol Probe Results

**Date**: 2026-08-29  
**Protocol**: `P5_H0` (27 epochs, identical to P4 except `h0_ratio: 0.10 -> 0.20`, `target_h0_ratio: 0.10 -> 0.20`)  
**Variant**: `A2`  
**Seed**: `42`  
**Evaluation Role**: `strict last` (Epoch 27 endpoint, global_step=36450)  
**Evaluator**: `UnifiedSegmentationEvaluator` (unified-eval-v1, threshold=0.5, anchor=3000, robust=600, h0=600)  

---

## 1. Metric Comparison: P5_H0 vs P4 (A2 Seed 42)

| Metric | P4 A2 Seed 42 | P5_H0 A2 Seed 42 | Delta (P5 − P4) | Relative Change |
|---|---:|---:|---:|---:|
| **Exact F1** | **0.6458** | **0.6275** | −0.0183 (−1.83 pt) | −2.83% (Pass $\le 0.02$ drop gate) |
| **Precision** | 0.5137 | 0.4999 | −0.0138 | −2.69% |
| **Recall** | 0.8695 | 0.8427 | −0.0268 | −3.08% |
| **F1@1bin** | 0.9062 | 0.9147 | +0.0085 | +0.94% |
| **F1@2bin (Tol)** | 0.9159 | 0.9258 | +0.0099 | +1.08% |
| **Gap (Exact-Tol)** | −0.2701 | −0.2983 | −0.0282 | — |
| **Anchor Split F1**| 0.6720 | 0.6567 | −0.0153 | −2.28% |
| **Robust Split F1**| 0.5154 | 0.5083 | −0.0071 | −1.38% |
| **H0 Sample FAR** | **0.7383** (443/600) | **0.5450** (327/600) | **−0.1933 (−19.33 pt)** | **−26.18%** |
| **H0 Max Prob Mean**| 0.6270 | 0.5341 | −0.0929 | −14.82% |

---

## 2. Gate FP.2 Evaluation

### Criteria
1. **Exact F1 Degradation Limit**:
   - Condition: $\text{Drop} \le 0.02$ absolute ($\text{Exact F1} \ge 0.6258$).
   - **Result**: $\text{Exact F1} = 0.6275$ (Drop $= 0.0183 \le 0.02$). **[PASS]**
2. **H0 FAR Suppression Rate**:
   - Condition: Relative reduction $\ge 50\%$ ($\text{H0 FAR} \le 0.3692$).
   - **Result**: $\text{H0 FAR} = 0.5450$ (Relative reduction $= 26.18\% < 50\%$). **[FAIL]**

---

## 3. Scientific Analysis

1. **Positive Effect of $h0\_ratio=0.20$**:
   - 增加负样本暴露比例确实有效抑制了纯噪虚警，H0 FAR 绝对值下降了 19.33 个百分点（从 73.83% 降至 54.50%），平均最大激活概率从 0.627 显著降至 0.534；
   - 容差指标（F1@2bin）甚至提升至 0.9258（+0.99 pt），且 Exact F1 保持在 0.6275（满足 $\le 0.02$ 的性能保持门禁）。
2. **50% 门禁未达标机理**:
   - $h0\_ratio=0.20$ 对应训练集中每 5 个样本有 1 个纯噪样本（正负比 4:1），对于纯白噪背景下高度非线性的时频能量波动，单纯 20% 的负样本暴露仍不足以将无信号时频图的虚警压至 36.9% 以下；
   - 根据 Trellis 执行纪律，执行 Agent 不得擅自尝试第三个超参数（如 $h0\_ratio=0.30$ 或加大 FAR loss 权重），在此停止并汇报人工决策。
