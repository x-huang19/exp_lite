# 第一阶段：冻结 A2/A2-S 的机制核查（2026-10-23）

本阶段完成，未启动、重启或终止训练。结论是三种情况并存：多数旧样本没有充分激发跨频格读取；A2-S 在少数可表示的大位移查询上仍选错候选；A2 有正确候选占主导、但弱帧输出仍无收益的样例。证据还不足以把最后一种情况唯一归因于 decoder，也没有证明或否定“沿同一条线读取优于同跨度固定频率读取”。两模型都有 line-aware 路径，不能用 A2-S−A2 代替这个对照。“全局+局部”在这里仍是框架，不是已证实的新贡献。

本报告取代前一份 REPORT.md 的本轮收口判断。no-corr 不是本阶段的前置条件；不因其缺项补跑。本阶段只用原 legacy_v4 分布，上一轮 opt-in compact-motion 产物未纳入本表或本阶段结论。

**模型与证据版本。** 两个 seed42 的原 status 都是 complete / training_exit_code=0；实际 last.ckpt 均为 epoch=26（已完成27轮）、global_step=36450。不是把配置的计划轮数当成完成轮数。

- A2：checkpoint SHA256 `9c460cb7ec1904102a06092b211182f9ebe26bfd94682f8b1220ac0d96edf115`；config SHA256 `0d91eab7deb2d37ae902c34b6739325dc4509569fe7aca0ae9d2077e9f8cd184`；阈值 **0.7708**。已有相关与软 offset 对齐，直接读取原帧 lag **+4/+8/+16/+32**；没有 null 类，也没有 L_corr。后续 temporal mixer 有双向处理，不能将其描述成完全无过去信息。
- A2-S：checkpoint SHA256 `dc8e8992bfa4880e8748dd11aae8824c2956f25db0f338ae9db95fac088ff403`；config SHA256 `8ee690bc8f3681b6213d54e365b46c9894bdb1679151966bef26414c5f8b0fd5`；阈值 **0.7847**。直接读取 **±4/±8/±16/±32**，含 null 与辅助对应监督。两模型还存在读取/门控等差别，收益差不能单独归于辅助监督。
- 数据 manifest SHA256 `c90c594f2551ada240539c94483e352a8e47ae54f33c4eb4044c64ecf17b6c4b`；test recipe SHA256 `15220dc6835dcf3f075ff4fcf85bf9f1b47423d828ccb51378d484d216853ce6`。600条配方与原 manifest 逐项一致，包含120个独立 pair_id。模型配置、checkpoint 身份、阈值和旧指标均已导出到 [frozen_models](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/frozen_models)。新探针加载前再次核对 checkpoint/config 的文件哈希。

两个阈值都来自原 validation 的统一规则：目标背景像素 FAR=0.001，10000-bin histogram 的最小保守分位边界。本轮没有重新定阈值。原 test 实际 FAR：A2 为30129/38222545=**0.07883%**，A2-S 为32050/38222545=**0.08385%**；原 H0 均为0/120样本、0/7864320像素。无新增 H0 推理。

明确缺项：已冻结的旧 test 结果没有全体 strong-neighbor recall、弱段匹配宽度、逐查询权重、分支移除结果和完整 logits；这些只能报告下面的小样本值，不能补成全 test 指标。精确训练时的完整源码快照未在所复用产物中找到：config 中 git_commit=null，run provenance 记录58e8867，manifest 另记 implementation_commit=d81a068；因此本轮源码 SHA 只表示诊断代码版本，不冒充 checkpoint 的训练源码哈希。

**共同定义。** 训练、validation 与 v4_mainline_evaluate 共用 `TrajectoryCorrelationLoss.build_targets`。目标线用 component_id 匹配，不能把 ID 当 list index；频格为 `floor((Hz−origin)/2)`；时间中心沿用训练目标的 `4t+2` 约定。事件格用“与任一原帧事件相交”，不要求格中心恰好是弱帧或 off 帧。这个中心约定不是对卷积感受野锚点的声明。mixed、unknown、boundary、collision 和 valid-mask 决策来自同一构建器，本阶段只增加可选审计输出；默认目标不变。entropy 使用实际 offset/null 分布；validation metadata 只在 loss/诊断使用，模型 forward 只接收输入谱。

相对4cea55f，进入本阶段前已存在一个必须单列的目标变化：频率边缘的软目标移除越界支持并重新归一化，版本 `v4-coarse-legal-support-v2`。旧 A2-S 按旧目标训练，本轮 v2 的覆盖/概率诊断不能称为“新目标训练验证”。本阶段没有进一步改变 loss、前向或数据；上一轮目标抽取与进入该轮前版本的15样本逐位回归证据继续复用。

**核心分层表。** 检测列复用已完成的 test；几何/监督列仅重建360个原 B/C/D 样本的标签和 metadata。每个 pair 内先汇总，再对 pair 等权平均，帧和 lag 都不是独立样本。位移取 B 的真实非零弱帧及合法活动源帧，不是只取粗格中心；±lag 在 pair 内合并。覆盖列为 A2-S 的8个 lag 定义，分母包括与事件相交但中心不在事件内的格，以及时间越界的格；A2 的直接读取仅对应正 lag 子集，逐正负 lag 结果另存于 JSON。

| 目标轨迹类型 | pairs | 平均绝对位移 Hz（±4 / ±8 / ±16 / ±32原帧） | B / C 正对应覆盖 % | C 粗格碰撞 % | C 有效候选支持重叠 % | A2 / A2-S 弱召回 % |
|---|---:|---|---:|---:|---:|---:|
| 全部 | 120 | 0.047 / 0.093 / 0.184 / 0.353 | 84.74 / 65.05 | 26.67 | 46.07 | 22.40 / 24.06 |
| constant | 36 | 0 / 0 / 0 / 0 | 90.10 / 76.91 | 17.01 | 16.67 | 24.31 / 26.39 |
| linear | 30 | 0.031 / 0.061 / 0.123 / 0.245 | 78.33 / 54.58 | 36.46 | 78.95 | 23.33 / 24.17 |
| local_bump | 8 | 0 / 0 / 0 / 0.063 | 85.16 / 72.66 | 25.00 | 0 | 6.25 / 12.50 |
| low_rate_modulation | 9 | 0.114 / 0.226 / 0.445 / 0.886 | 92.36 / 77.08 | 13.89 | 75.00 | 22.22 / 22.22 |
| piecewise_linear | 17 | 0.115 / 0.227 / 0.455 / 0.839 | 77.94 / 58.09 | 23.16 | 53.85 | 17.65 / 22.79 |
| smooth_random_walk | 20 | 0.090 / 0.173 / 0.335 / 0.614 | 86.88 / 56.88 | 38.75 | 61.54 | 28.13 / 26.25 |

CSV：[core_table.csv](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/core_table.csv)。逐 pair、逐正负 lag 的原始位移、计数、pair 分位数和分母：[population.json](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/population.json)。支持重叠列仅在有有效正对应的 C 格上计算，再对可用 pair 平均：全部行为89个 pair，不能把46.07%解释成120对中发生身份交换的比例。粗格碰撞统计使用4帧块内的实际组件占据；支持重叠是不同组件的软 offset 支持相交，两者不是一个量。

linear 在32帧内的原帧最大位移只有 **0.3745 Hz**；8对 local_bump 中，±4/8/16帧内的弱段位移全部为0，±32帧也只有1对非零。全体43/120对在这些弱段/lag上完全无位移。仅 **3/120对** 在任一配置 lag 达到至少2 Hz，最大2.3878 Hz。原数据确实存在动态例子，但激发跨 L3 频格读取的例子很少，不能把“大多数 sub-grid”写成“全部没有运动”。

所有时频范围内的正确源格都在当前 ±3 offset 的候选范围内；候选可用率为93.91%，余下是时域边缘。B/C 的最终 ignore 比例为9.17%/28.85%（包含既有规则传播的 ignore），直接粗格碰撞比例为8.02%/26.67%；B/C 没有 mixed/off/unknown 导致的弱格排除。仍被监督的 C 查询有明显同线/邻线支持重叠，所以“同线支持上的高权重”经常不能辨认证据来自哪条线。正确候选存在、组件可区分、输入信号可辨识是三个不同条件，本轮没有把频格分离当作输入可辨识性的证明。

旧 test 的弱召回若按全部544个弱帧合并，是127/544→133/544，即原报告的 **+1.10个百分点**；表中 pair 等权结果为 **+1.67个百分点**。D误补的 pair 均值为1.67%→2.08%，未匹配率为69.40%→69.73%。定位误差只在有匹配的 pair 上定义；同一110个可用 pair 上为0.6107→0.6242 Hz，必须与未匹配率一起看。邻线冲突均值52.08%→52.29%只称**检测干扰 proxy**。这是单seed描述，不做显著性宣称。

**固定案例与实际分支响应。** 先复用了预先固定的旧 val p0/p1/p2 输入、logits 和权重缓存，没有重跑它们。全 test 几何统计完成后，按“任一合法弱帧/lag位移≥2 Hz”选中全部3个 pair：test p10/p71/p109；选择不使用模型得分，ID 在推理前写入 [selection.json](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/dynamic_probe/selection.json)。两模型各9次 B/C/D 前向，共18次；记录真实空间 lag 权重，并复用编码器特征移除 mixer 最终 residual 重新解码。这个移除探针不是普通时序/固定频率对照。图中蓝色为目标、绿色为强邻线；右列为 lag 权重乘条件 offset/null 概率，处在 non-null 归一化之前，不等于对最终输出的线性贡献。

- **选错证据的动态例子：[p10](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/dynamic_probe/probe-p0.png)。** 弱段43–46帧，查询中心46位于弱段内，lag=−32的同线源位移+2.150 Hz，正确支持为offset +1/+2。A2-S在B的同线支持概率只有9.89%，固定频率offset0为46.99%，null为40.67%，该 lag 权重31.79%；C对应值为6.71%、65.78%、18.21%，lag权重32.59%。正确候选可表示，但该查询没有选中主要同线证据，B/C弱帧均0/4。A2没有直接−32候选，不能用它在这里作同跨度对照。
- **找到候选但弱段没有改善：[p109](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/dynamic_probe/probe-p2.png)。** +32 lag的中心位移为+2.247 Hz，同线/强邻线支持互不相交。A2在B/C给正确同线支持75.07%/76.37%，该lag权重99.65%/99.60%；但两模型B/C弱帧仍均0/1，移除最终residual后仍0/1。A2-S在该lag的同线支持只有3.07%/6.03%，null为69.05%/53.33%。C的强邻线保留A2为250/256、A2-S为248/256。必须保留时间尺度限制：弱帧是176，查询中心是178；这个例子证明粗格中存在被正确加权的同线候选，尚不足以证明弱帧自身的对应正确或唯一定位 decoder 断点。
- **不能判为身份恢复的检出：[p71](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/dynamic_probe/probe-p1.png)。** C的目标事件查询全部没有有效正对应，存在粗格碰撞。两模型C的弱帧匹配均1/1、匹配宽度均1个原频格，但强邻线保留均0/256；移除residual后弱匹配仍1/1。这里只能报告检测/匹配现象，不能称为沿线读取成功或身份交换。旧val p0也有C弱帧成功但候选支持重叠；[旧val p1](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/probe-p1.png) 展示了A2移除residual后丢失弱检出、A2-S高同线支持主要落在共享候选上的不同情况。

在这3个动态 pair 上，两模型弱召回 pair 均值均为16.67%，移除 residual 后仍16.67%；D误补均0/6原帧。最终分支对其他线帧有作用：A2的未匹配率从移除时94.37%降到完整时61.06%，A2-S从76.24%降到61.22%，所以不能说分支完全失效。完整模型的 pair 平均定位误差为0.5721/0.5638 Hz，强邻线保留为34.11%/34.64%（各3×256邻线帧）。唯一匹配的弱帧来自上述有歧义的p71，宽度为1；其余弱段没有匹配，宽度为缺项而不是0。没有证据表明本组靠变宽获得了弱召回，也没有全 test 宽度结果可以排除这一问题。

新batch1前向的弱检出、弱帧分母、D误补及off分母与旧测试全部一致；7/18个场景的全体线帧匹配数相差1–2帧，详见 [dynamic_probe/audit.json](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/dynamic_probe/audit.json)。原因尚未确认（历史评估使用batch4；未保存全量输入/logits以作逐像素定位）。主表继续使用冻结历史结果，没有静默覆盖它们。上述小样本定位/强线/宽度/干预值只属于本次前向。

图中星号表示该lag被平均的查询中至少一个没有正对应目标；灰色包括未标注查询，不能一概解释为读取错误。中列画的是目标原频格的概率，正式检测指标仍使用±2 Hz内的一对一匹配，两者不能混用。

**短停发边界。** 原test中，1帧off为40对、2帧为44对，两者都没有纯4帧off格；4帧off为36对，仅9对存在纯off格，其余受起始相位影响。经过边界、碰撞等有效性约束，目标事件格的平均null监督覆盖为5.31%。同时，原分辨率272/272个off帧在目标位置都是有效负监督。不能因此声称模型完全没学停发；本轮没有把mixed格全标null，也没有延长off。停发/H0始终是误补边界检验。

**本阶段交付与边界。** 新增可选目标审计和缓存统计/绘图工具，25项针对性CPU测试通过；1/2/4帧相位、边界/碰撞、目标ID、mask、pair等权和候选权重划分均有检查。前一轮已通过的entropy/validation metadata检查继续复用。CPU全体统计241.4秒；GPU4上18次前向与加载/绘图总计27.8秒，没有optimizer或backward。本轮只重绘修正过的图，不重复模型前向；第一次动态缓存读出因局部变量遮蔽文件路径失败，修复后直接复用缓存，失败日志保留。

代码仍在迁移后的 `exp`，HEAD=e2d2647；原目录 `exp` 的4cea55f未修改，已有CAU/实测/迁移改动全部保留。未commit/push。最小本阶段增量为 [stage1_incremental.patch](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/stage1_incremental.patch)，相对前一轮冻结源码；此前相对4cea55f的变化见 [focused_vs_4cea55f.patch](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/focused_vs_4cea55f.patch)。当前 `src/`、`scripts/`、`config/`、`tests/` 中338个Python/YAML文件的冻结快照 SHA256 为 `a745f2ec86403bb6f43cca104c47dd642e8e9047acd61751304dafe11fa00c6b`，文件级清单见 [source_manifest.json](/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/stage1_population/source_manifest.json)。大产物不入Git。

此阶段证实了数据激发不足、粗格歧义、代表性动态查询的错误读取，以及“粗格候选被正确加权但弱帧无净改善”的有限反例；没有完成同跨度固定频率对照、没有唯一确定需要替换尺度还是融合接口、没有得到新方法的训练收益。保留A2已有的line-aware能力作为研究起点，本轮不进入新数据/核心改动/训练阶段，不继续扩展A2-S组合来证明既有设计。
