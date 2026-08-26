# F2 正式训练运行登记与工件布局说明（2026-08-26）

## 运行登记

| Run | GPU | 目录 | 启动方式 |
|---|---|---|---|
| P4_A2_seed6 | 0 | `runs/trajlg/P4_A2_seed6` | `trajlg_formal_launch.py --rung A2 --model-seed 6 --execute` |
| P4_A3_seed6 | 1 | `runs/trajlg/P4_A3_seed6` | 同上（A3/seed 6） |
| P4_A2_seed42 | 2 | `runs/trajlg/P4_A2_seed42` | 同上（A2/seed 42） |
| P4_A3_seed42 | 3 | `runs/trajlg/P4_A3_seed42` | 同上（A3/seed 42） |
| P4_A2_seed7777 | 4 | `runs/trajlg/P4_A2_seed7777` | 同上（A2/seed 7777） |
| P4_A3_seed7777 | 5 | `runs/trajlg/P4_A3_seed7777` | 同上（A3/seed 7777） |

六行 audit 通过、变体参数量与 P1 完全一致（A2=11,431,460；A3=12,312,917）、
课程阶段切换经日志核对正确（0-2:-20 → 3-5:-22 → 6-8:-24 → 9-11:-26 → …）。

## 工件布局差异（重要，评估前必须整理）

P1 筛查时 Lightning 的输出落在 `<run_dir>/lightning_logs/version_0/`；
本轮 Hydra（version_base=1.1，chdir 默认开）把 Lightning 根目录改到了
`<run_dir>/outputs/<YYYY-MM-DD>/<HH-MM-SS>/lightning_logs/version_0/`。
训练语义不受影响（同一代码路径、同一 config 解析），但目录层级不同。

**每个 run 训练正常结束后的固定整理步骤**（在容器内执行）：

```bash
cd /workplace/exp_lite/runs/trajlg/<run_name>
mv outputs/<date>/<time>/lightning_logs .
rm -rf outputs
# 整理后即可用 scripts/trajlg_evaluate_checkpoint.py 的标准路径评估
```

约束：只能在进程结束后执行；不得移动未完成 run 的任何文件。

## 中途状态快照（2026-08-26 首检）

- 六 run 均健康：epoch 9–11 / 27，处于 `-26 dB` 固定段，loss 有限且平稳；
- 训练期旧指标（仅作参考）：A2s42 anchor_f1=0.5931(ep6)、A3s42 anchor_f1=0.5308(ep5)、
  A3s7777 best_anchor 已到 0.6470(ep2)；robust_f1 全体 ~0.47–0.51 区间；
- GPU0–5 各占 ~5.6–5.8 GB；GPU6/7 被其他负载占用，与本实验无关。

## runs/trajlg 根目录整理

`p1_endpoint_eval.log` 与 `f0_last_epoch_eval.log` 移入 `runs/trajlg/logs/`
（两者未被任何 Trellis 文档引用；P1 五个 run 目录内容一律不动）。

## 结束后待办

1. 逐 run 执行上面的整理步骤；
2. `scripts/trajlg_evaluate_checkpoint.py --role best_anchor` 与 `--role last`
   （含 width 诊断，已在 2e06808 修复）；
3. 汇总 per-seed 表进入 Gate F3（见 implement.md Phase F3）。
