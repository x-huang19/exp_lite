# 低频近邻弱线检测的冻结验证证据

在同一误报预算下，稠密 f＋H 的弱线检测领先；直接读谱的 32 槽把孤立线重复降到 1，仍漏掉大量已定位的双线中心。降阈可追回其中一部分，同时会接受更多重复和背景报告。[根目录实验结果](../../已有实验结果.md) · [下一轮 A/B](../../.trellis/tasks/11-23-direct-line-query/prd.md)

| 文件 | 能复查什么 |
| --- | --- |
| [实验比较](comparisons.json) | FLDNet 与稠密 f＋H 的验证及既有测试主表、开关补集数据验收、稠密 C、候选四槽、短段关联、直接九槽和 32 槽。每个原始汇总的归档路径与 SHA-256 在 `sources`，32 槽的训练量和实录激活数另列。 |
| [逐点漏检](overall-miss-audit.json) | 各组从几何覆盖、状态胜出到正式报告的损失，以及两个中心均在 0.05 Hz 内却都未报的实样（片段 26121000_13，第 27 帧，从 0 编号）。 |
| [固定槽覆盖](fixed-slot-coverage.json) | 允许逐帧换槽、整段固定不同槽两种事后上限。已知真值且忽略虚警；同帧双中上限与总体真点上限分别最大化。 |
| [阈值与虚警](threshold-data.json) | 冻结工作点、0.70、半数门限漏点、追平 FLDNet 及全追回的代价。保留原严格大于判据、分数并列组和未知频带掩膜。追平 FLDNet 的工作点经原评分器逐母复核。 |

## 复算入口

从仓库根运行。按当前挂载设置 `WORK` 为 node09 本地的实验父目录，`ARCHIVE` 为同一项目的共享归档父目录。默认节点路径如下。原始输入包含训练好的模型的冻结读数和参考标签，首次读取时会核验清单与摘要。前三次复核均只需 CPU。图可由 JSON 重绘。

```bash
WORK=/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence
ARCHIVE=/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence
/opt/conda/bin/python -m scripts.audit_direct_query_misses "$WORK" "$ARCHIVE"
/opt/conda/bin/python -m scripts.audit_direct_query_fixed_slots "$WORK" "$ARCHIVE"
/opt/conda/bin/python -m scripts.audit_direct_query_thresholds "$WORK" "$ARCHIVE"
/opt/conda/bin/python -m scripts.collect_line_query_results "$ARCHIVE"
```

重绘时将 `FONT` 设为可读的中文字体文件，输出重定向到运行目录。

```bash
/opt/conda/bin/python -m scripts.plot_direct_query_thresholds \
  evidence/line-query-20261123/threshold-data.json "$FONT" > "$WORK/threshold-froc.png"
```

两轮 query 训练、导出和评分走[同一入口](../../scripts/direct_line_query_control.py)，逐帧判分走[原评分器](../../scripts/single_band_frame_detection.py)。归档中 `direct-line-query-32-20261123a/validation/{args.sh,frozen.json,source.sha256,source/}` 保存当次命令、身份和源码，模型末步 SHA-256 为 `ddce63391c52f13f0b6b0f473d824ef1a4aff9b5a5d2b08d9ef942c90ce7d3ad`。仓库稠密骨干的训练损失还支持早期同格损失对照；32 槽实验取冻结的解码特征，所用特征前向与归档一致。共享归档中的 `query32-case-review-20261123a/frozen-query-cases.pdf` 保存全谱及细节图册，`query32-threshold-review-20261123a/threshold-froc.png` 保存阈值曲线。

## 从录音到训练和验证

先按录音划分训练、验证与既有测试，再把独立合成的分量注入划定的背景。正式训练的 9,600 母和冻结验证的 4,640 母使用两个独立入口；另有 576 个多源母仅补充训练。数据清单记录母键、视图及摘要，设备上的录音、NPZ 与权重沿用原归档。[录音划分核验](../../scripts/audit_single_band_scale_recordings.py) · [训练制数](../../scripts/single_band_scale_train_data.py) · [验证及既有测试制数](../../scripts/single_band_scale_formal.py) · [多源训练补充](../../scripts/single_band_formal_data.py)

独立弱线开关补集的 `plan` 和 `render` 两步在 `dense-fldnet-budget-switch-validation-20261123a` 下运行。生成器会核对录音清单、正式制数源码与已冻结主表的摘要，再写入请求、逐母配对视图和验收分母。这里保存当时执行的脚本原件，其 SHA-256 为 `c227fbea302e2571c0b52e071067ed6ca34477808e2ffa65fd78c9c77c2e7526`。复查已有 181 对时可直接读取 `supplement-manifest.json` 与 `supplement-result.json`。[补集原始入口](source/supplement.py) · [补集运行位置与验收结果](../../.trellis/tasks/11-23-dense-fldnet-budget-switch-validation/CURRENT_STATE.md)
