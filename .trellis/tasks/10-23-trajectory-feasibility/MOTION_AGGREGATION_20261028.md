# 线谱运动相容时序聚合：前向与对照核查

2026-10-28，基于 `ee83dd6`；用户明确将主线定为局部跨帧频率对应、置信门控与时序证据聚合。本记录第一阶段，不把历史对照或拟开展实验写成新结果。双候选损失保持默认关闭且停止扩展；输入使用 raw-minmax 加从原输入计算的 equalized。

## 实际前向与边界

已完成的归一化对照是 `raw_minmax_20261027` 的 A2 固定频率模型，而非 A2-S：raw-minmax 与 equalized 进入 GroupNorm 局部编码器，L3 累积 stride 为时间4、频率2。Q/K 从 pre-Drift L3 逐 lag/offset 移位计算归一化相关；无效候选置零后经结构编码，产生 per-lag offset logits 与 sigmoid confidence。mixer 先对 L3 做 Drift，再从 post-Drift 特征生成 V；每 lag 沿 offset 有效域 softmax 读取 `(t+lag,f+offset)`，同一套位移用于 K 和 V；由 post-Drift 特征生成的 lag softmax 加权各时延，经融合及短/长时序混合后，以 bounded residual scale 和 confidence 调制差值并加回 Drift 特征。训练时 line truth/ID不进入 forward。

归一化固定模型 offset 只有 `[0]`，offset softmax 在合法位置退化为1，保留相关编码、confidence、value/融合与学习的 lag 权重，并不是移除相关体的纯卷积时序分支。待比较的 line-aware A2 用 `[-3,-2,-1,0,1,2,3]`，L3 单位对应原频率2Hz，`[1,2,4,8]` 对应原始 `[4,8,16,32]` 帧（此配置原始1s步长）。A2-S 是不同后续增量：双向lag、null联合概率、pre-Drift V 和 non-null质量门控；已停止的 Lpos/line-balanced/dual loss 不属于本次主体。

边界检查发现：A2 的无效 offset 被屏蔽；全无效 lag/位置按原 FP32 路径贡献零，但无效 lag 的权重质量被丢弃，**不会跨 lag 重归一化**。原代码注释误写重归一，既有固定读取测试明确锁定未重归一行为；现仅更正注释，不改历史语义。直接向 `_soft_align` 输入 FP16 logits 时，`clamp_min(1e-8)` 在半精度下溢，产生 NaN；实际 Lightning AMP 的 softmax 会提升到 FP32，原训练小批量 loss 有限。唯一数值修复是低精度 logits 在有效域归一化前提升为 FP32；FP32逻辑不变。直接 FP16 的部分/全无效结果和梯度有限，真实 AMP 下新旧实现逐位一致；31个相关测试通过。不得据此修改或重写历史训练/阈值结果。

一批真实 C 缓存输入及已保存 line-aware 初始化在 AMP 下前后向有限；对 loss 乘4096后 offset head 和 confidence head 参数梯度分别为约 `7.74e-7`、`1.83e-5`（已除缩放），不把未缩放 FP16 梯度下溢误判为断路。没有 optimizer step。四张首选 A100 当时均有计算进程，临时诊断使用空闲 hx4 A40 GPU5。

## 预选固定组查询

复用既有 validation 几何清单 p15/p20 的 C；以已训练的 raw-minmax 固定模型、其冻结阈值0.7836，对两个原缓存 batch 各一次 FP32 forward。输出与缓存 logits 最大差均为0；只在前向后用 GT 找首个弱帧。图和逐查询数值在 `runs/trajectory_feasibility_20261023/motion_aggregation_20261028_preflight/`。

| 查询 | 原弱帧 / 目标 Hz | L3 网格锚点 | confidence | lag32权重 |
|---|---|---|---:|---:|
| val p15 C | 171 / 151.566 | (42,75) | 0.9827 | 0.9764 |
| val p20 C | 75 / 200.624 | (18,100) | 0.9851 | 0.9351 |

这些是固定 offset0 模型的两个查询，不证明全体门控从不抑制证据，也不是归一化 line-aware 权重。L3网格锚点不是经验感受野中心。旧未归一化 line-aware 四对探针曾观察 p20 邻线支撑占优、p15同线支撑占优；与本轮归一化模型不同，不能当作新模型结论。

## 一组受控比较及缺项

现有历史 line-aware / fixed 两臂均未归一化，不能与本次 raw-minmax 对照混排成处理收益。归一化 fixed 已完成27轮/last，数据、seed、AMP、缓存与验证阈值完整；归一化 line-aware 尚缺。拟只补后者：复用保存的 line-aware 初始化、相同数据顺序与预算，并采用 raw-minmax，原损失且双候选/Lpos关闭。两个保存初始化的297个同形共享张量逐位一致；结构编码器输入通道形状不同，line-aware 独有offset head。参数量11431460对11424600，差6860（约0.060%），是同规模但非严格等参数；本对照隔离带有对应头的频率读取范围及相关体形状，不能宣称仅改变采样坐标。各自在 validation 同目标FAR标定，独立冻结到同一开发测试和旧分布；双线歧义另列，pair等权。

`runs/v4_followup/real/` 已有 S5/S59 各两段256秒实测谱及旧 A2-S epoch4 图；原生参考尚未可靠标注。后续同输入两模型图仅作定性观察，不能由旧模型图冒充该比较，也不能声称原生定量准确率。新 line-aware 尚未训练或评估。
