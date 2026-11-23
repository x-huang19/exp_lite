# 按线均衡局部频率监督：本轮结果

2026-10-26，exp，基于已完成matched-fixed。缓存检查、默认关闭的唯一监督
增量和正确性测试已完成。**不启动训练；严格训练准入暂未确认。** 未重启
centered-offset、five-point/query-swap，未改变旧结果、阈值、数据或模型分支。

## 瓶颈证据

实际评价器没有NMS：阈值连通段→每段argmax→全场一对一匹配，原容差2 Hz、
阈值0.7927。检查既有600个validation缓存，重点为120个C pair的272弱帧。
局部峰形观察另用固定±1 Hz窗、平顶取一个峰、两线一对一分配，不修改检测
指标；无峰高显著性门槛的输入峰也可能是噪声。

| 互斥观察分类 | 帧数 | 至少出现一次的pair数 | pair内比例再等权平均 |
|---|---:|---:|---:|
| 输入未观察到双峰 | 209 | 104 | 74.58% |
| 输入观察双峰，输出缺峰或偏出±1 Hz窗 | 38 | 28 | 13.75% |
| 输入/输出双峰均在，但未同时超过冻结阈值 | 20 | 18 | 9.79% |
| 局部双峰保留，全场匹配仍冲突 | 2 | 2 | 0.63% |
| 输入双峰且最终两线保留 | 3 | 2 | 1.25% |

63帧输入观察双峰。全部272弱帧中，阈值以上局部双峰12帧，最终局部双峰
仍为12帧；后处理致双峰丢失0帧。全场一对一的双线保留7帧，不能与局部
观察混用或把第三条线的分配冲突称为网络合峰。不支持优先修NMS/后处理。

缓存没有clean分量/独立无噪声组件，未为补组件重新仿真。不能称209帧物理
不可分辨，也不能将63帧全部认作真实弱线可分辨正例。初版混用全场分配和
局部峰形，已保留attempt01_global_matching；修正仅复用同一缓存，无模型前向，
并补反例测试。例图按每类缓存顺序首例选取：p0/f17、p2/f66、p12/f158。
图中黑叉为最终检测、灰带为阈值连通段；缺峰分类包括位置偏移，不等于全部合峰。

## 唯一增量与公式

仍在BiEGPGLGLoss入口，替换local BCE的正监督组织方式。local头来自L1原生
stride(1,1)，local/seg均为256×256、1 Hz格。开启时拒绝低分辨率或经插值
伪装的local头；定位仅用高分辨率seg。无新头、attention、offset或可学习参数。

配置：`model.loss.local.line_balanced.enable=false`；固定半径r=1 Hz，定位
权重0.1，原local总权重0.05、seg权重1保持。GT只在共享裁剪之后进入loss。

每条线i、原帧t建立独立支持
`W_it={k: |origin+k*df−f_it|≤1 Hz}`。仅active、非true-off/unknown/boundary且
有效的位置参加正监督。U_i取W内有正GT且只属于本条潜在活动线的像素；
支持占用也考虑unknown/boundary邻线。共享/无法归属的正像素回退原像素正BCE，
不删标签、不硬指定身份。令N=Σvalid、a_i=valid·y·1[U_i]：

\[
 c_i=\frac{\sum a_i\,\mathrm{softplus}(-z^{local})}{\sum a_i},\quad
 \rho=\frac{\sum_i\sum a_i}{N},\quad
 L_{line}=\frac1{|I_+|}\sum_{i\in I_+}c_i.
\]

I_+是有可归属正像素的线。先每线除自身权重和，再在线间平均；不按长度、
支持宽度或amplitude加权。ρ保留原总体正监督量，避免正类整体放大冒充均衡。

定位只用全窗有效、不截边、至少含两个可表示频格、且不与任何其他活动/
不确定线支持重叠的帧T_i；间距≤2r即跳过，不造谷。窗内定义：

\[
 p_{itk}=\frac{\sigma(z^{seg}_{tk})}{\sum_{j\in W_{it}}\sigma(z^{seg}_{tj})},\quad
 \mu_{it}=\sum_{k\in W_{it}}(origin+k\,df)p_{itk},\quad
 L_{pos}=\frac1{|I_{pos}|}\sum_i\frac1{|T_i|}\sum_{t\in T_i}
 \left(\frac{\mu_{it}-f_{it}}{1\mathrm{Hz}}\right)^2.
\]

只在本线2/3格窗内归一化，以logsigmoid稳定实现；没有全频softmax或跨线互斥。
空集合取连接计算图的0。最终：

\[
 L'_{local}=\underbrace{\tfrac1N\sum valid(1-y)\,\mathrm{softplus}(z^{local})}_{原背景负项}
 +\underbrace{\tfrac1N\sum_{未归属正像素}valid\,y\,\mathrm{softplus}(-z^{local})}_{原正项回退}
 +\rho L_{line}+0.1L_{pos},\qquad L=L_{seg,original}+0.05L'_{local}.
\]

没有在旧local BCE上重复加同义BCE。其他活动线正标签不作负样本；off/H0
保留原负监督。质心约束不保证过阈值或尖峰存在，不能等同检测成功。
缺metadata报错，H0显式空tracks合法。train/val已接线，推理forward仍仅输入谱。
关闭时旧调用、loss/logs/梯度保持原样；旧checkpoint不冒充新目标已训练验证。

## 覆盖、正确性与训练决定

既有600个validation标注的覆盖检查（local用零占位，不报告新模型loss）：
1,073,664个已知活动定位候选，836,100个可用，覆盖**77.87%**；237,564个
因重叠跳过。可归属正像素覆盖**92.31%**，其余保留原正BCE。日志暴露分子、
分母、重叠跳过及覆盖，不能只看平均覆盖率。

反向证据：**120个C pair内各线有效活动长度都相等。** 原GT每线每帧一个正格，
弱化不删正标签，原BCE在理想无歧义正格上已近逐线等权。不能声称它给强线
更多标注权重；若未来有收益，还需将局部位置约束与单纯“均衡”解释区分。

50项CPU检查通过，1项既有GPU大图测试按环境跳过。覆盖单线、强弱双线、
长短/宽支持归一化、重叠、off、H0、unknown/valid/物理原点、不可表示/边界、
关闭完全等价、FP32/FP16极小概率有限梯度、共享裁剪、task train/val接线及seg项不变；另测
连通段吞峰反例和全场分配冲突反例。语法/diff通过。小张量前反向只做正确性，
无optimizer step或新正式模型前向。

**训练决定：暂不判定严格门槛已满足，不提供实际启动命令，不启动完整或短
续训。** 有网络端候选定位/置信瓶颈，但输入峰未确认目标特异性，原逐线标注
权重明显失衡的假设也未获支持。原matched-fixed初始化仍存在，seed42、
5400样本/epoch、27epoch数据流可复用；只有后续证据足够才制定唯一增量启动
方案。若只能续训，必须基线/增量同checkpoint、同步数，不能只给增量额外预算。

未来仍须val确定相同背景FAR工作点，一对一匹配，同时报告弱召回、定位MAE/
未匹配、两线分别保留、邻强吸附proxy和off假补。旧test只作开发证据；放宽
容差、增误补或牺牲邻线不算成功。不自动追加核查、模块、分布或训练。

独立产物：`runs/trajectory_feasibility_20261023/readout_training/line_balance_20261026/`
内result.json（含全部观察向量）、coverage.json、evidence_table.csv及3图。
未修改其他研究任务。用户已授权将本轮代码、测试与结果说明提交推送至exp；
运行缓存保留原目录，不纳入Git。交付复用上述50通过/1跳过记录，无重复实验。
