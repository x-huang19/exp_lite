# 归一化模型：对应分数到读取权重的定位

以`7c953bee44aeebea88eaa12a18a0d923c5d813db`为起点，沿原4个metadata预选
validation pair的B/C/D，在hx4 A40 GPU5做4批FP32 eval/no_grad前向；四批
logits与原缓存逐位一致，checkpoint与状态未变。补存所有12个事件完整区段
及前后8帧logits，以及63个事件/邻近网格查询的全部lag/offset分数、概率、
有效mask与Q/K/V、aligned/fused/delta的逐通道向量；仅前向后用GT定查询。
`runs/trajectory_feasibility_20261023/shared_score_probe_20261030/queries.pt`
为完整中间证据，`analysis.json`为离线计算；不纳入Git。共4批encoder，无训练。

Q/K归一化点积→候选mask→28通道相关体→3×3结构编码和GroupNorm/GELU→
独立类别线性offset head→每lag有效候选softmax→lag权重（来自Drift特征的
独立线性head）→对post-Drift V按相同坐标读取→融合和confidence残差。

63个所选事件及邻近查询全部选offset +1和32秒lag，lag32均值99.833%；其中
C事件格5个，中心确在弱段2个，不能当作全数据独立样本。偏好并非由显式bias
单独造成：对主导lag的赢家与次优候选，用`z=W h+b`分解为显式bias、空间
均值投影、局部偏离；p20-C中心74分别约`.093 + 1.560 − .390`，p15-C中心174
约`.093 + 1.560 − .357`。只用bias平均winner概率16.16%，加入均值项65.63%。
p20 lag赢家相对次优分解约`.240 + 7.572 − 2.089`；lag头也有集中倾向，但本轮
只改offset评分。CPU线性重算与GPU logits最大差.000462，63个查询峰值索引均
一致；精确缓存复现发生在GPU原模型，CPU差异不用于重新决定正式阈值命中。

原相关对身份并不可靠：p15中心174同线/邻线独有质量27.6%/27.3%，p20中心74
26.0%/28.2%；p20中心不落在唯一弱帧75内。尽管如此，offset类别固定偏好
及其放大位置已得到新模型数据支持，不把原相关完美作为更正前提。
单一拟改动：选用同一可学习正比例对每个候选的现有Q/K相似度共享打分，
初值为1；不引入offset类别bias，原结构编码保留供confidence使用，保持lag、
mask、V、融合、范围、损失、归一化和数据。方向/候选同步变换、mask、梯度和
有限值须验证；比例只是相似度温度，不能保证学到线身份或改变lag集中。
