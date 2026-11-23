# 沿线读取 / 固定频率读取：启动与评价协议

2026-10-23。本轮用户授权推进到训练正常启动后结束，不等待27轮完成。
两组训练及原有实验均禁止重复启动；没有自动重启或追加队列。

## 本次决定

一次性核查已冻结compact_motion_v1的64个训练场景和120个validation pair，
每对B/C/D，复用既有p20缓存；没有新的模型前向或test访问。
当前正lag4/8/16/32原帧下，训练抽样有16/64对跨读取格，validation有34/120对；
其中目标与邻线源频率的两个STFT支撑格分开者分别10/64、23/120。
达到1Hz者仅7/64、11/120，达到2Hz者0/64、1/120。仍是小位移为主的数据。
弱事件1/2/4帧及各起始相位均保留；训练抽样D的158/158个off原帧为有效负样本。

按几何预选8个validation pair后检查原谱。p20在真实源位置有可用强度差异，
另一些样本接近噪声或位置支撑重叠。跨格/GT可分不能直接称输入可辨识；
没有证据唯一指向一次尺度或融合替换。因此本轮采用默认两组，保持现有L3
读取尺度与所有主干/融合/loss，不启动第三组，不改数据配比或漂移。
具体数值及限制写在运行目录eligibility/result.json和decision.json。

## 两组及固定版本

运行根：`runs/trajectory_feasibility_20261023/readout_training/`。

| 组 | 物理GPU | 跨时刻候选 | 参数数 |
|---|---:|---|---:|
| along | 4 | A2学习偏移-3..3个L3频格 | 11,431,460 |
| fixed | 5 | 同lag、offset0相关与读取 | 11,424,600 |

两组均从随机初始化训练，seed42、27轮×5400条、batch4、原SNR课程、原AdamW
及seg+0.05 local loss。公共297个状态张量逐位相同；固定组只保留必要的
单候选相关输入，删去概率恒为1时没有训练作用的偏移预测头。隐藏宽度固定28。
保留A2 aligned分支的value投影、拼接融合、confidence、时序混合和decoder；
confidence输入也限定到该组候选。必要头部参数差异6860单列，不称严格等参数。
固定组仍具有与沿线组相同的局部频率感受野，不是频率完全隔离的模型。

exp HEAD为e2d2647，未commit/push；实际执行的是运行根source/的冻结副本。
源身份SHA256：`cca1f9660503ac7985320bdb354b4850cbe4def8e48f323e7f53b8002f83d8c8`。
345个源码/配置/测试文件逐项校验；protocol.json包含完整配置、初始化、数据
及源码身份。公共状态SHA256：
`cda6195c0b67f1bd2f405bf6c66e72c11072e2c6e84a463a2ffd6b0b6e562d75`。

检查：14项读取/相关/已有坐标干预测试通过，另1项启动审计测试通过；5个
新增/修改Python文件编译通过。两组resolved config只在候选集合和各自
路径/身份字段有差异；现有生产checkpoint读取器回载两个初始化文件均
All keys matched，逐位校验通过。核心模型修改仅为单候选时移除无作用的头。

## 开训及正常启动条件

hx4 UID/GID20240803，/workplace/conda/bin/python；physicalGPU4/5分别独立
单卡DDP、不同MASTER_PORT。OMP/MKL线程2，DataLoader workers12；TMPDIR与
MPLCONFIGDIR各自位于run内。由已有src.train.train、task、curriculum及loader
执行；新的脚本只冻结初始化/版本及记录启动，不另建训练循环。

每组的绝对命令形如：

```text
/workplace/conda/bin/python <run-root>/source/scripts/trajectory_readout_train.py --run-dir <run-root>/along
/workplace/conda/bin/python <run-root>/source/scripts/trajectory_readout_train.py --run-dir <run-root>/fixed
```

启动前写launch.json与DO_NOT_RELAUNCH，实际PID/PGID随后补齐。stdout/stderr
各写training.log。启动审计确认初始权重身份后重置公共随机状态，记录前若干
batch的sample_id及首batch输入/标签/valid哈希，之后每轮保留样本顺序哈希。
两组都完成至少8步、loss/梯度有限、参数已更新、单卡rank和显存正常、首批
数据及顺序一致后，本轮结束。训练继续在后台运行。

预期终态：各自status.json为training_complete、唯一last.ckpt、config_final.yaml。
训练失败写failed并保留日志，无自动重跑。训练完成不等于评价完成；本脚本
不自动校准阈值或执行test，下一轮先检查实际进程与终态文件再评价。

**启动已核验，2026-10-23 17:24:12 CST。** along PID/PGID2917390已记录12步，
fixed PID/PGID2917391已记录20步；均单卡rank0，loss与梯度有限，参数确实更新。
首步loss分别0.08257876/0.08258113；前8批sample_id顺序完全相同，首批输入、
标签及valid-mask哈希完全相同。峰值分配显存分别4.144/3.943GB，设备占用
5524/5318MiB。精确命令、独立端口及环境在各自launch.json；机器核验记录
为运行根startup_verified.json。按用户要求在此结束持续推进，后台训练继续。
这些数值仅证明正常启动，不是沿线方法的性能结果。

2026-10-23 18:58运行核查发现吞吐异常，详见[RUNTIME_AUDIT.md](RUNTIME_AUDIT.md)。
两组仍在按冻结协议训练，但全程detect_anomaly与NFS源码栈查询带来明显开销。
本轮未停止或修改训练；当前耗时不能用作方法固有成本对比。

随后用户明确要求修复。已按[RUNTIME_REPAIR.md](RUNTIME_REPAIR.md)在完整首轮
checkpoint处恢复两组，统一关闭异常检测。新PID沿线2932796/GPU4、固定2928555/GPU5；
步时恢复到约0.266/0.263秒，模型/AdamW/StepLR/AMP恢复状态和第二轮起始数据
一致性已验证。原数据、seed及27轮总预算保持。固定组未保存尾段回滚已单列记录；
最终评价仍按下文既定规则执行。旧protocol与resolved config保留，实际恢复配置
和源码身份位于运行根runtime_repair，当前fit配置位于各组config_at_fit.yaml。

## 看新test之前固定的评价规则

- 使用last.ckpt；各自在相同validation上按10000-bin保守分位规则校准
  背景像素FAR目标0.001。冻结阈值后只做一次新test评价；报告实际FAR分母。
- 总体B/C弱召回及逐pair差值全部报告。按有效原帧lag的最大位移分为0、
  (0,1)、[1,2)、≥2Hz；另外标注同线候选可表示/邻线软支持重叠，以及粗格
  中心是否落在弱事件内。这是几何分层，不冒充观测可辨识性结论；源谱
  强度和正确对应权重用作机制解释，不按预测结果筛掉失败pair。
- 定位沿用2Hz一对一匹配，报告弱帧连续误差、共同匹配帧误差、各自匹配
  误差及未匹配率；同时报告全C与弱帧处强邻线保留、两线同时检出和宽度。
  单峰不能给两线重复计成功，邻线冲突只称检测干扰proxy。
- D和H0只作边界检验；短off不延长，mixed不改为全null。两组A2均无null，
  相应指标不适用。旧分布单列回归，不能混排成新训练的改前组。
- “净收益”的保守表述要求动态弱召回改善，并且定位、强邻线保留、宽度、
  D误补及虚警未显示代价；任一护栏恶化均明确报告权衡，不只选召回一列。
  不根据test再设置可接受恶化幅度、改匹配容差或改分布。单seed仅判可行性，
  不称统计显著；无净收益则停止扩展当前组合，不追加模块/多seed/长训。

## 执行偏差与保留记录

- CPU审计attempt01因NumPy bool写JSON失败，未改变生成器；确认退出后只
  修序列化并复用已有3份样本缓存。attempt02完成，原日志和选择清单保留。
- 初次配置准备在解析Hydra的显示用now标签时失败，尚未构造模型或启动
  训练；空输出目录保存在preparation_attempt01，原日志保留。固定显示tag
  后第二次准备完成，不改变训练/数据参数。
- 第一次pytest命令含不存在的测试文件，未执行测试；纠正路径后通过上述
  15项检查。没有额外短训、optimizer预热或被终止的训练。

2026-10-24，两组训练和固定评估均已完成。最终last checkpoint为epoch26/step36450；
val阈值0.7905/0.7927已冻结。核心对照、旧分布回归和配对失败图见
[READOUT_RESULTS.md](READOUT_RESULTS.md)。当前组合未证明动态沿线读取净收益，
按既定规则停止扩展，不追加训练或阈值搜索。
