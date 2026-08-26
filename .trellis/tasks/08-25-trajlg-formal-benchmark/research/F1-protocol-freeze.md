# F1 正式 Cohort 协议冻结记录（2026-08-26）

前置：Gate F0 判定已获人工确认（survivor=A3 维持；矩阵维持 A2/A3）。

## 冻结身份（六行共用）

| 字段 | 值 |
|---|---|
| protocol | `P4`：fixed [-20]×3 → [-22]×3 → [-24]×3 → [-26]×3 → [-28]×3 → mixed[-28,-19]×12，共 27 epochs |
| model seeds | 6 / 42 / 7777（每 seed 下 A2、A3 成对） |
| data seed | `20260724`（semantic-v3 清单 generator seed；运行时写入 `data.dataset.seed`，与模型种子分离） |
| manifest | `/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724/dataset_manifest.json`，sha256 前缀实测 `367b13`（与 `EXPECTED_MANIFEST_PREFIX` 一致） |
| cohort code commit | `2e06808`（width 直方图设备修复后；audit/run_config 已记录） |
| 环境 | hx4 容器，PyTorch 1.11.0+cu113，8×Tesla V100S-PCIE-32GB，单 run 单卡 |
| 训练入口 | `scripts/trajlg_formal_launch.py`（resolve→audit→注册→按 P1 同款 Hydra 覆盖发射） |

## 每行启动命令模板（A 族）

```
python scripts/trajlg_formal_launch.py --rung <A2|A3> --model-seed <s> --execute --gpu <n>
# 等价训练命令（cwd=run 目录）：
CUDA_VISIBLE_DEVICES=<n> python train.py --config-name train_bi_eg_traj_lg \
  seed=<model_seed> data.dataset.seed=20260724 data.dataloader.num_workers=12 \
  gpus=1 trainer.max_epochs=27 \
  new_snrs=[20,22,24,26,28] new_epochs_per_snr=3 new_mixed_epochs=12 \
  model.pglg.experiment_variant=<A2|A3>
```

与 P1 实际启动方式逐字段同源（seed/data.dataset.seed 分离、num_workers=12、
gpus=1 单进程、cwd=run 目录），仅新增 P4 课程参数。

## 固定的评价口径

- 验证人口：`simulate_data_test_frame256/snr_-{20..28}_val.txt` 五个清单
  （3000 anchor）+ robust 600（seed 1729 流）+ 评估期注入 `val_h0.txt`（600）；
- evaluator：unified-eval-v1，threshold=0.5，post-processing 共享 adapter；
- 主终点 Exact F1（overall）；支持指标 ±2bin/gap、robust、per-SNR、H0 sample FAR；
- checkpoint 角色：`best_anchor/best_robust/best_combined`（训练期旧指标选择，
  仅作参考）+ `last.ckpt`（严格 27 轮终点，正式主读数）；
- 评估入口：`scripts/trajlg_evaluate_checkpoint.py --role best_anchor|--last`
  （width 诊断已在 `2e06808` 修复，可安全开启）。

## 运行目录（audit 已通过，见各目录 audit.json/run_config.json）

runs/trajlg/P4_{A2,A3}_seed{6,42,7777}

## 纪律

正式 cohort 发射后冻结 architecture/loss/evaluator/protocol。基础设施错误可以
相同 identity 重跑；模型结果差不是改协议理由。中途不看部分结果调整剩余矩阵。
