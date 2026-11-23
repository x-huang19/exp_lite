# Lpos 受控实验：有限分析证据包

2026-10-27。用户明确要求整理、提交并推送本轮代码、负结果和必要分析缓存。
本目录是这一轮的有限缓存归档例外，不开放整个 runs/ 或 checkpoint 入库。

结论保持不变：不支持 `L_original + 0.005 Lpos` 带来弱检出与定位联合收益，
停止该增量，保留 matched-fixed。默认 Lpos 开关关闭，不启动任何训练。
完整解释见 [POSITION_SUPERVISION_RESULTS.md](../../.trellis/tasks/archive/2026-11/10-23-trajectory-feasibility/POSITION_SUPERVISION_RESULTS.md)。

2个分片合计1,337,933字节（约1.28 MiB），包含92个文件。
分片按 manifest.json 中的顺序拼成一个 ZIP；manifest 记录分片与内部文件的
大小及校验值。原运行目录保持不动。包内包括：

- 新旧配置、已保存的训练身份/终态、全部27轮数据顺序、验证阈值、验证/开发
  测试/旧分布指标、逐 pair 汇总、成本与公平性检查、修复记录及必要测试记录。
- 两模型原验证预测得到的10000-bin背景直方图，可独立复现0.7927/0.7914阈值。
- 预定选图 p26/p118/p0 的 B/C/D，共9个样本。保存原图所用事件前后各8帧
  上下文、完整256频格的原精度输入、GT、valid及两模型 logits，不降精度；
  保留原始帧起点、物理频率坐标、裁剪后线标注、完整位置监督掩码及弱帧结果。
- 3张最终配对图及选图记录；仅导出已有缓存，没有新模型前向、坐标探针或仿真。

完整 checkpoint/optimizer、全量 val/test/legacy 预测、巨量中间特征和运行日志
不放入 Git，仍在原 durable run。这个包能复核阈值、pair差值/区间和选定失败
样例的完整频率一对一匹配与位置有效掩码；不能单靠它重新前向整个测试集，
或独立逐像素重算全部样本的 FAR。完整像素 FAR 的原缓存核验结果随包保存。
旧测试仍是开发证据，不是独立测试；pair区间不覆盖跨seed训练变异。

从仓库根目录用匹配环境校验，无需GPU或checkpoint：

```bash
CUDA_VISIBLE_DEVICES= /workplace/conda/bin/python scripts/trajectory_lpos_evidence_verify.py
```

恢复到不存在或空目录（拒绝覆盖已有文件）：

```bash
CUDA_VISIBLE_DEVICES= /workplace/conda/bin/python scripts/trajectory_lpos_evidence_verify.py \
  --restore runs/restored-lpos-controlled-20261027
```

在 podID=4 使用 `/opt/conda/bin/python`。脚本逐项校验文件，重放18组已选弱帧
结果、完整定位掩码、验证分位阈值及pair级区间；不构建或加载训练模型。
ZIP内保留仓库相对路径；历史绝对路径和原结果未改写。导出配方随包保存，
它依赖原运行缓存，不是训练或新实验入口。

本轮已完成全部文件校验、空目录恢复、18组已选弱帧结果与完整掩码精确重放、
阈值与pair区间重现，记录见 verification.json。既有训练正确性检查复用原记录，
不为交付重复训练或推理。
