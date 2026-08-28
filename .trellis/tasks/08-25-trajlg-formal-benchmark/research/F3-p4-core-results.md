# Phase F3 — P4 Formal Cohort Strict-Last Core Results & G1 Decision

**Date**: 2026-08-28  
**Protocol**: `P4` (27 epochs = 5 fixed single-SNR stages × 3 + mixed[-28,-19] × 12)  
**Evaluation Role**: `strict last` (Epoch 27 endpoint, global_step=36450)  
**Evaluator**: `UnifiedSegmentationEvaluator` (unified-eval-v1, threshold=0.5, anchor=3000, robust=600, h0=600)  

---

## 1. Strict Last-Epoch Per-Seed Results

| Run | Variant | Seed | Exact F1 | Precision | Recall | F1@2bin (Tol) | Gap (Exact-Tol) | Robust F1 | H0 FAR | H0 Max Prob |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P4_A2_seed6` | A2 | 6 | 0.4705 | 0.3993 | 0.5725 | 0.8891 | −0.4186 | 0.5081 | 0.6500 | 0.598 |
| `P4_A3_seed6` | A3 | 6 | 0.4141 | 0.3527 | 0.5015 | 0.9107 | −0.4966 | 0.5033 | 0.7533 | 0.638 |
| `P4_A2_seed42` | A2 | 42 | 0.6458 | 0.5137 | 0.8695 | 0.9159 | −0.2701 | 0.5154 | 0.7383 | 0.627 |
| `P4_A3_seed42` | A3 | 42 | 0.6016 | 0.4664 | 0.8471 | 0.9004 | −0.2988 | 0.4954 | 0.8667 | 0.686 |
| `P4_A2_seed7777` | A2 | 7777 | 0.5353 | 0.4356 | 0.6942 | 0.8494 | −0.3141 | 0.4888 | 0.8050 | 0.649 |
| `P4_A3_seed7777` | A3 | 7777 | 0.5028 | 0.4103 | 0.6492 | 0.8743 | −0.3715 | 0.4851 | 0.8933 | 0.698 |

---

## 2. Same-Seed Paired Deltas (A3 − A2)

| Seed | $\Delta\text{Exact F1}$ (pt) | $\Delta\text{F1@2bin}$ (pt) | $\Delta\text{Robust F1}$ (pt) | $\Delta\text{H0 FAR}$ (pt) | $\Delta\text{Gap}$ (pt) |
|---:|---:|---:|---:|---:|---:|
| 6 | **−5.63** | **+2.16** | −0.49 | +10.33 | −7.80 |
| 42 | **−4.42** | **−1.55** | −2.00 | +12.83 | −2.87 |
| 7777 | **−3.25** | **+2.48** | −0.37 | +8.83 | −5.74 |
| **Mean ± Std** | **−4.43 ± 0.97** | **+1.03 ± 1.83** | **−0.95 ± 0.74** | **+10.67 ± 1.64** | **−5.47 ± 2.02** |

---

## 3. Gate G1 Classification & Scientific Analysis

### 3.1 Criteria Evaluation
1. **G1-A (A3 Core Positive)**:
   - Requires $\text{mean}(\Delta\text{Exact}) > 0$ and $\ge 2/3$ seeds positive.
   - **Result: Failed** ($\text{mean} = -4.43$ points; 0/3 seeds positive).
2. **G1-B (Localization Mismatch)**:
   - Requires $\text{mean}(\Delta\text{Tol2}) > 0$ and $\ge 2/3$ seeds $\Delta\text{Tol2} > 0$.
   - **Result: PASSED** ($\text{mean}(\Delta\text{Tol2}) = +1.03$ points; 2/3 seeds positive: seed 6 is $+2.16$, seed 7777 is $+2.48$).

### 3.2 Scientific Finding
- **Observation**:
  - Trajectory Memory 在宽松容差下展现出长程一致性增益（2/3 seeds 的 F1@2bin 达到 0.9107 与 0.8743，高于 A2），表明长程轨迹线索确实有助于在线谱模糊、断裂区域召回信号。
  - 但当前的加性恢复分支（`restored = local + alpha * gate * global`）引入了全局时序特征的粗粒度残差，导致窄带脊线精确坐标模糊，Exact F1 下降 3.25~5.63 点，Exact-to-tolerant gap 进一步拉大。
- **Inference**:
  - 当前结构存在明确的 **Localization Mismatch**，符合预先定义的 `G1_CLASS = LOCALIZATION_MISMATCH` 判定。
  - 全局轨迹证据应作为局部特征的校准/调制因子（`local_modulation`，仅保留同源一致性增强），而不应粗粒度直接叠加到高分辨率局部脊线上。

---

## 4. Gate D1 (H0 Protocol Sanity) Trigger Evaluation

- **A2 Three-Seed Median H0 FAR**: $0.7383 > 0.50$
- **A3 Three-Seed Median H0 FAR**: $0.8667 > 0.50$
- **Trigger Condition**: Both medians $> 0.50 \implies$ **`D1_TRIGGERED = true`**.

---

## 5. Next Steps
1. 执行 Phase F4 诊断：实现 `scripts/trajlg_threshold_diagnostic.py`，进行多阈值（0.50~0.70）扫描，判断 H0 误报是 calibration shift（可恢复）还是协议级缺陷；
2. 执行 Branch B：实现并验证 `A3LP`（Local Modulation 恢复分支），按 `seed42 -> seed6 -> seed7777(仅冲突)` 进行因果验证。
