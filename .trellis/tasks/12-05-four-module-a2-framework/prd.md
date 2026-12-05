# exp_lite 四模块框架瘦身与基线验证

## 目标

把 exp_lite 当前 A2 联合训练的实现、架构图和论文表述统一到四个模块，围绕弱动态线谱的跨帧对应、选择性证据聚合和逐时刻定位。先完成框架审计，再以冻结基线判断实现精简是等价整理还是模型改动。

## 需求与约束

- 固定目标分支 `codex/line-motion-correspondence` 的审计基线 `d1948aa032e948d0b45c06cf5da6b807279f33bb`。科学对照采用 2026-12-04 A2 联合训练第 10,176 步，第七轮 A 用于既有横向比较。
- 主架构包含 Line-aware Feature Encoding、Line-motion Correspondence、Correspondence-guided Aggregation & Decoding、Query-based Line Trajectory Readout。多尺度 U-Net 在模块 3 内，模块 4 保持 32 槽。
- 保留原生 STFT 网格、双路谱、掩码、lag、offset、匹配、五项损失、监督分母和负例定义。物理 on/off、观测 unknown、定位可信度和报告置信分别处理。
- 本轮框架交付为可复核的审计、可编辑 SVG 和精简/验证计划。后续实现只动经调用链确认可省的计算或重复组织，独立命名实际 A2 配置。长期身份记忆、目标级推理和新的模型或损失在范围外。
- 关断残点和开关整对成功是独立保护项，结论须与主表的近邻弱线和回升结果一起给出。自然实录的未标注分量仍属未知。

## 验收

- [x] 确认真正生效的 A2 和张量接口，列出五项训练损失、有效采样层级、可瘦身项及证据限制。
- [x] 从冻结预测、权重、评分器和现有评分产物核对基线身份与摘要，刻画关断和空场景的退化。
- [x] 四模块图按真实前向包含 L3 对应、mixer 和 U-Net、raw/equalized 向 query 的支路，并标明 32 槽及 A2。
- [x] 逐项实施显式 A2、共享适配和辅助头旁路。用同权重、同输入验证主路张量、掩码、输出、五项损失及优化一步，并检查历史入口和加载兼容。
- [x] 等价分支已验收。保留原末步权重并逐值核对冻结关断补集。同预算重训仅在参与主路的模型数学改变时启动。[等价与关断收据](../../../evidence/four-module-comparison-20261205/README.md)

[审计正文](../../../audit/four_module_baseline_audit.md) · [结构设计](design.md) · [实施和验证](implement.md) · [当前状态](CURRENT_STATE.md)
