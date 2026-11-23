# A2读取坐标干预：结果与方法收缩（2026-10-23）

结论：读取坐标对现有A2的输出确有作用；尚未得到“动态弱段因沿同线读取
而获得净改善”的证据。停止扩展当前A2-S组合，继续以A2已有line-aware路径
为研究起点。本结果没有依据选择新增模块、改loss/门控或启动新训练。

## 执行与可比性

按先于结果固定的 [ALIGNMENT.md](ALIGNMENT.md) 执行一次，只复用旧validation
p0/p1/p2及已选定的compact-motion validation p20，四对共20个A/B/C/D/H0输入。
两种模式是同一个A2 checkpoint的正常读取与固定offset0干预；每个输入只编码
一次，然后复用中间特征重新计算mixer/decoder。保留相同lag、lag权重、confidence、
value/Drift、残差比例与decoder。GT/metadata未进入前向或干预函数。

A2 seed42、epoch26/step36450、checkpoint SHA256
`9c460cb7ec1904102a06092b211182f9ebe26bfd94682f8b1220ac0d96edf115`，
阈值沿用0.7708。20次正常前向与旧缓存logits逐位相同，20次decoder原样重放
也逐位相同；lag logits与Drift特征不变；运行前后所有参数/buffers哈希相同。
全部338个阶段1源文件哈希未变。没有修改生产前向、监督、数据或阈值。

环境：hx4，UID/GID20240803，/workplace/conda/bin/python，physical GPU4
（UUID GPU-13322c39-2899-c105-1119-d94f51d10dfb），PID/PGID2911978。
加载/推理/状态校验阶段9.23秒，另有CPU计分与绘图。共20次完整前向，
没有backward、optimizer、训练、进程终止或重新校准；任务已正常退出。

## 核心结果

以下检测指标先在pair内汇总，再对pair等权平均；旧分布3对与紧凑动态1对
分开。定位误差仅条件于各模式匹配到的线帧，配合未匹配率阅读；不是在完全
相同匹配帧上的精度对照。FAR单列实际有效背景像素计数，不把像素作为独立实验。

| 验证样本 | 读取方式 | pairs | 弱召回 % | 强邻线保留 % | 定位MAE Hz | 未匹配 % | D误补 | 背景像素FAR % |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 旧p0/p1/p2 | 学习偏移 | 3 | 33.33 | 1.43 | 0.4578 | 67.50 | 0/6帧 | 0.08799 |
| 旧p0/p1/p2 | 固定offset0 | 3 | 16.67 | 1.82 | 0.4565 | 70.09 | 0/6帧 | 0.07325 |
| 紧凑动态p20 | 学习偏移 | 1 | 50.00 | 89.45 | 0.4369 | 78.64 | 0/1帧 | 0.06242 |
| 紧凑动态p20 | 固定offset0 | 1 | 50.00 | 83.98 | 0.4469 | 87.45 | 0/1帧 | 0.07283 |

旧组FAR计数为842/956934、701/956934；motion组为198/317185、231/317185。
H0均无虚警：旧组0/196608像素（3场景），motion组0/65536（1场景）。
有匹配的弱段宽度均为1个原频格；旧组学习/固定模式分别仅2/1个pair有弱匹配，
motion均仅1个pair。缺少匹配时宽度未定义，不记为0。邻线干扰proxy旧组两模式
均66.67%、motion均0；它不表示身份交换，也不保证弱帧处强邻线被保留。

### 弱帧事件揭示的限制

- 旧p1-C的弱帧180：目标253.1611Hz，强邻线254.1611Hz。学习偏移在253Hz
  产生一个1格预测峰，目标格概率0.7867；offset0为0.7461，未跨原阈值。
  这证实坐标选择会改变一个弱帧的检测，但两模式都没有检出该强邻线，整个
  C场景强邻线均0/256；阶段1对应支持也有重叠。不能把它当作邻线可区分的
  动态弱段净收益。B中两模式均未检出。
- motion p20-C的弱帧75：目标200.6243Hz、邻线204.6243Hz；两模式都只有
  202Hz的1格预测峰，按原±2Hz规则计为弱匹配，误差1.3757Hz。原floor目标格
  概率分别0.4835/0.5009，均未过阈值；该弱帧的强邻线两模式也均未检出。
  因此50%弱召回不能描述为“准确恢复目标频率且保留邻线”。全C强邻线
  229/256对215/256的差别发生在其他帧；B中两模式仍均未检出弱帧。
- 旧p0-C在34Hz的单峰同时位于目标与邻线匹配容差内，且更接近强邻线，
  解释必须保留干扰proxy。没有修改匹配容差来改变本轮结论。

逐弱帧候选及原匹配重放见
[weak_event_peaks.json](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/coordinate_probe/weak_event_peaks.json)。
这是离线检测匹配的展开，不是新身份评价指标。

## 问题收口与下一步界限

1. **诊断共同定义已清理。** 继续复用阶段1，不以此次新统计为由重训。
2. **读取到输出的通路有作用。** 原样decoder重放一致，坐标干预会改变输出；
   “整条路径断路”不成立。短弱帧没有增益仍不能唯一归因于decoder。
3. **动态弱段的主张仍缺关键证据。** motion样例的弱检出对坐标干预不敏感；
   其他线帧改善不能代替弱段机制证据。旧样例的阈值跨越含邻线歧义，也不能
   替代主张。当前A2-S组合继续叠加没有依据。
4. **先验不能解决未辨识问题。** 输入可分、粗格候选可分、value特征含有同线
   信息是不同条件；L3时间4帧/频率2Hz与1/2/4帧短事件之间仍有尺度接口问题。
   后续若继续，只补输入/表示的可辨识性证据，识别单一必要改动后才做同预算
   对照；不凭本探针任选改尺度或融合。

本次固定坐标仍沿用A2学习得到的lag/confidence与含频率邻域的value特征，且
属于训练后的干预。原阈值下两模式的FAR也不同。它不是独立训练的固定频率
基线，更不是在同FAR下的性能排名；不能据此证明或否定最优沿轨迹聚合。
本轮没有形成需要立刻启动的训练方案；保留已冻结compact-motion候选，不再
改分布来制造位移或按test结果挑参数。

## 产物与版本

- [逐pair核心表](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/coordinate_probe/core_table.csv)
- [完整计分与一致性检查](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/coordinate_probe/result.json)
- [预注册输入/源码身份](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/coordinate_probe/protocol.json)
- [旧p1配对图](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/coordinate_probe/legacy-p1.png)
- [紧凑动态p20配对图](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/coordinate_probe/compact_motion-p20.png)

本轮新增一个诊断脚本及三个确定性测试；测试4.71秒通过。检查固定频率确为
offset0而非均匀读取、越界源不产生证据、L3 decoder重放与参数状态保持。
脚本SHA256 `9d1d16704b15fe673ea48ceefe1424673d11e23cbd69364a3cd8bb7b67dd08b7`。
Git仍为迁移后exp/e2d2647加未提交更改；原exp/4cea55f未改动，未commit/push。
缓存绘图/统计可用 --summarize-only，无须再次运行模型。
