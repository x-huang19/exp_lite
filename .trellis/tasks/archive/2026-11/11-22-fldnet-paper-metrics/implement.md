# 执行计划

1. **先锁评分定义。** 按 [PRD](prd.md) 核对作者原文的命中、误警、阈值，在任务内的 `CURRENT_STATE.md` 记录出处、结论和缺项。用纸面小例核算命中、重复预测和空图。命中任一文献停点就交接缺项，后续步骤均不启动。
2. **再锁输入与模型。** 使用 node09 原运行 `weak-line-data-scale-formal-20261120a/data/test` 的冻结清单，从既有 4,640 母中按 `native_background_unknown == false` 核对 2,160 个完整标注母。保留有效区域及不可定位区间，记录排除量；不可判位置不得充作背景。入表前锁定母键与清单摘要、场景分组、真值落格、忽略掩膜和汇总单位。复用[现有分组实现](../../../../../scripts/single_band_frame_detection.py)的单线母、自然近邻弱分量和 `event.visible` 定义。两臂读取相同谱图、频轴和时间轴，各用随权重冻结的预处理。
3. **核对冻结读出。** 下表路径相对于 GPFS 归档根 `/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/`。记录权重摘要、实际推理源码/配置，以及两臂映射到原文评分输入的唯一规则。使用原检测器分数；定位质量头在验证已停用。主表在跨帧连线前计分。若原文评整图响应，应使用 FLDNet 原始响应和稠密模型对应格的活动分，核准轴序、格坐标、分数语义和原文阈值；若原文评频点，则使用各自冻结的相应读出。映射必须不依赖真值或测试表现。缺必要的稠密响应时，每臂至多从冻结权重导出一次；稀疏峰缓存不能当完整响应图。

   | 模型 | 权重及 SHA-256 |
   | --- | --- |
   | FLDNet | `weak-line-paper-fldnet-20261121a/step-2400.pt` · `f23ed64ac84ebd9948f8f65cb539d63b50676655799df6a7e7c950f119111a05` |
   | 稠密 f＋H | `single-band-dense-hann-20261122a/arms/dense+h/step-2400/step-2400.pt` · `dc6884e4d1c8240699177a392ef2d52df4194334cfa1c104ea7bc8e395c601a9` |

4. **评分并交接。** 若权重或清单身份不符、原文所需真值无法确定，或一种输出必须额外拟合才能比较，停止在评分前并记录原因。通过后，用一个评分器一次生成三行主表，保存逐母计数、工作点和汇总。复用同批预测与既有冻结接续规则，在完整标注母的可判回升事件上出附表；事件资格取自冻结真值，不按门后有无候选筛分母。无法生成可比轨迹时注明缺项，保留检测主表。一次输出即收口，记录范围、误警代价和结论。

[FLDNet 历史权重与清单](../11-21-weak-line-paper-baselines/CURRENT_STATE.md) · [稠密模型与读出](../11-21-isolated-line-detection/CURRENT_STATE.md) · [质量头验证停点](../11-22-dense-hann-location-quality/CURRENT_STATE.md) · [运行约定](../../../../spec/engineering/experiment-runtime.md)
