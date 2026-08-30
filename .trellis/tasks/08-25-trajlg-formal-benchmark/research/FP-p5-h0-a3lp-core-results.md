# Phase FP.3 — P5_H0 A3LP seed42 Core Comparison Result

**Date**: 2026-08-29  
**Protocol**: `P5_H0` (27 epochs; `h0_ratio=0.20`, `target_h0_ratio=0.20`)  
**Variants compared**: `A2` vs `A3LP` (local-modulation restore, multiplicative agreement calibration)  
**Seed**: 42  
**Evaluation Role**: strict last (Epoch 27 endpoint)  
**Evaluator**: UnifiedSegmentationEvaluator (unified-eval-v1, threshold=0.5, anchor=3000, robust=600, h0=600)  
**Run configs**: `runs/trajlg/P5_H0_A2_seed42`, `runs/trajlg/P5_H0_A3LP_seed42` (provenance git `09bd9f5`, created UTC 2026-08-29T03:28)  

---

## 1. Metric Comparison (P5_H0, seed 42)

| Metric | A2 (P5_H0) | A3LP (P5_H0) | Δ (A3LP − A2) |
|---|---:|---:|---:|
| **Exact F1** | **0.6275** | **0.6140** | **−1.35 pt** |
| Precision | 0.4999 | 0.4801 | −1.98 |
| Recall | 0.8427 | 0.8514 | +0.87 |
| **F1@2bin (Tol)** | **0.9258** | **0.9162** | **−0.96 pt** |
| F1@1bin | 0.9147 | 0.9036 | −1.11 |
| Gap (Exact−Tol) | −0.2983 | −0.3022 | −0.39 |
| Anchor Split F1 | 0.6567 | 0.6438 | −1.29 |
| **Robust Split F1** | **0.5083** | **0.4918** | **−1.65 pt** |
| **H0 Sample FAR** | **0.5450** | **0.5983** | **+5.33 pt** |
| H0 Max Prob Mean | 0.5341 | 0.5500 | +0.016 |

---

## 2. FP.3 Classification (same Exact/tolerant logic as G1, seed 42)

- **G1-A (A3LP core positive)**: ΔExact = −1.35 pt (< 0) → **FAIL**.
- **G1-B (localization mismatch)**: ΔTol2 = −0.96 pt (< 0) → **FAIL** (under P5_H0 the A3LP does not even retain the tolerant gain; unlike P4 where A3 had ΔTol2 = +2.16/+2.48 on seeds 6/7777).
- **Conclusion**: In P5_H0, `A3LP (seed 42)` does **not** beat `A2 (seed 42)` on Exact, tolerant, robust, or H0 FAR.

**Seed-42 candidate = A2.**

---

## 3. Cross-protocol Effect of P5_H0 on A3LP

Comparing the A3 family across protocols (seed 42; both used to measure the protocol factor, not the architecture factor):

| Metric | P4 A3 seed 42 | P5_H0 A3LP seed 42 | Δ (protocol) |
|---|---:|---:|---:|
| Exact F1 | 0.6016 | 0.6140 | +1.24 pt |
| F1@2bin | 0.9004 | 0.9162 | +1.58 pt |
| H0 FAR | 0.8667 | 0.5983 | **−26.84 pt** |

→ The `h0_ratio=0.20` protocol correction again massively reduces H0 FAR (−26.8 pt) while slightly improving Exact, confirming the protocol factor is the dominant H0-FAR lever. The A3LP *local_modulation* architecture (implemented as Branch B) recovers part of the P4 A3 exact deficit (+1.24 pt vs P4 A3) but still trails A2 under the corrected protocol.

---

## 4. Current Adaptive State

Per `implement.md` FP.3:

- [x] P5 probe (A2 seed42) evaluated — approved for continuation (user Route A)
- [x] A3LP implemented (Branch B, `restore_mode=local_modulation`) and trained `P5_H0 A3LP seed42`
- [ ] Seed-42 candidate determined: **A2**
- [ ] Next: run `P5_H0 A2 seed6` (candidate seed6) to confirm direction consistency with seed 42 (both GPU4/5 available); freeze if consistent; seed7777 only on conflict
- [ ] `ACTIVE_PROTOCOL=P5_H0`

---

## 5. Next Step

Launch `P5_H0 A2 seed6` (fresh, GPU4/5) + strict-last eval. No third protocol factor search. If A2 seed6 direction agrees with seed 42 → freeze `TrajLG-final = A2`, `ACTIVE_PROTOCOL = P5_H0`, then proceed to F6/F7 baselines (FREQ, B0).