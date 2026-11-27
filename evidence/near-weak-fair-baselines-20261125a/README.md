# 强线近邻弱线等预算对照

第七轮 A、FLDNet 和 MDL 使用同一冻结开发验证和 28,002 个误报点上限。训练各累计 53,280 次更新、426,240 次主图曝光和 1,504 次同母关弱附带曝光。自然近邻组中 A 找回的弱线和同帧双线最多。5–9 线留出的 38 个可判帧上，FLDNet 双中 30 帧，A 双中 17 帧，MDL 为 0。短预算、配对置信区间及开关、拥挤、跨谷结果可从冻结终态回读。[Trellis 终态](../../.trellis/tasks/archive/2026-11/11-25-near-weak-fair-baselines/CURRENT_STATE.md)

## 可在 Git 中回读的证据

| 内容 | 文件 |
| --- | --- |
| 训练和验证清单摘要、种子 42、有效批大小 8、A 的权重沿革、评分器摘要和 224 个主表母帧键 | [输入锁](input-lock.json) |
| 三方工作点、误报、近邻弱线与双中、逐帧命中、配对区间、短预算参考及三项边界 | [冻结主表](main-table.json) |
| 两条基线的检查点摘要、各段实际样本顺序、曝光计数、首尾损失、耗时及显存 | [FLDNet 训练收据](fldnet-training.json) · [MDL 训练收据](mdl-training.json) |

这些 JSON 是 GPFS 已发布文件的逐字节副本。原始谱图和预测缓存保存在 node09，末步权重、详细计分和关键运行日志随 GPFS 主归档保存。四个 JSON 的 SHA-256 可以从仓库根回读。[原归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/main/SHA256SUMS) · [本目录校验清单](SHA256SUMS)

```bash
(cd evidence/near-weak-fair-baselines-20261125a && sha256sum -c SHA256SUMS)
```

## 现有数据与用途

输入为 30–285 Hz 单频带、256×256 谱图，时间格距 1 秒、频率格距 1 Hz。线谱具有逐源活动与可定位标签，实录背景中有未知区域。主表在 4,640 个验证母上回读，只用其中完整标注的 2,160 个合成母、552,960 帧定工作点。近邻主表统计同一批 84 个合成帧与 140 个实录注入帧。历史测试的数据划分和结果保存在早期任务中。[数据验收与划分](../../.trellis/tasks/archive/2026-11/11-20-weak-line-data-scale/CURRENT_STATE.md) · [早期结果汇总](../line-query-20261123/README.md)

下表路径以 node09 实验父目录 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence` 为起点。

| 用途 | 母场景与视图 | 清单位置 |
| --- | --- | --- |
| 原训练 | 9,600 母，合成 7,200，实录注入 2,400 | `weak-line-data-scale-formal-20261120a/data/train/manifest.json` |
| 多源扩充训练 | 576 母 | `direct-line-query-20261123a/wide/train/manifest.json` |
| 固定训练顺序 | 五段续训，每段 81,408 次主视图曝光，后四段各加 376 次关弱视图 | `direct-line-query-ranking-20261123a/protocol.json` |
| 冻结开发验证 | 4,640 母，主表 224 帧，跨谷 601 项 | `weak-line-data-scale-formal-20261120a/data/validation/manifest.json` |
| 同背景开关 | 冻结补集 128 母，其中 80 母提供 181 对可判帧 | `dense-fldnet-budget-switch-validation-20261123a/supplement-manifest.json` |
| 多线留出 | 48 个 5–9 线母、16 个 10–17 线压力母，每母三种邻线条件各有开关视图 | `single-band-joint-crowding-20261125a/manifest.json` |
| 第九轮数据对照 | 960 个 5–9 线远间距替换母，在单独对照中训练 | `direct-line-query-far960-20261125a/replacement-plan.json` |

第九轮保持第七轮 A 的结构和优化步数，替换 960 个原训练母，增加远间距伴线覆盖。远间距留出的重复报点减少，原实录注入同帧双中由 96/140 降至 19/140，最终保留第七轮 A。该替换清单与 64 母多线留出均和本轮等预算续训隔离。[第九轮和多线数据记录](../../.trellis/tasks/11-23-direct-line-query/CURRENT_STATE.md)

## 代码入口

冻结输入、训练及计分可分别从各脚本的命令行入口核对。末步汇表复用已有运行目录中的评价 JSON。[输入核验](../../scripts/near_weak_fair_inputs.py) · [匹配续训](../../scripts/near_weak_fair_train.py) · [冻结工作点](../../scripts/near_weak_fair_score.py) · [边界和汇表](../../scripts/near_weak_fair_evaluate.py)

既有逐线和多线实验的入口随当前代码保存。实录原生背景峰的标注升级保留单独开关，已冻结的主表继续使用其原评分器快照。[逐线 A](../../scripts/direct_line_query_owner.py) · [同母多线数据](../../scripts/single_band_crowding.py) · [远加数据替换](../../scripts/direct_line_query_far_data.py) · [原生背景制标](../../scripts/build_native_background_labels.py)
