# 逐线 query 执行与交接

## 第九轮等预算远加对照

本轮已完成一次等预算训练和末步评分。依据原保护项停点保留第七轮 A。[第九轮执行结果](CURRENT_STATE.md)

只训练一个换数据的实验臂，比较对象是已完成的第七轮 A。先锁清单，再验收数据，最后一次训练、一次末步评分。

1. **锁定替换位置和留出母。** 以 A 的原排程为底稿。在 9,600 个主训练母中筛选纯合成、2–4 条线、核心配方为 `natural` 或 `visible`、视图恰为 `reference` 和 `swap` 的母，排除原审核关弱对。现有 1,210 母符合。按核心配方 × 背景配方（白噪声、有色噪声、非平稳噪声）的母数成比例分配 960 个名额，取整后按余数从大到小补足，余数相同按组名排序。组内按 `SHA256("far960/" + 原母键)` 升序取母，选中后按原清单顺序填回。保留其余 8,640 个主训练母和全部 576 个扩充母，含所有实录、空场景、孤立线和原关态对照。[原排程与视图摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/protocol.json)
2. **生成 960 个独立母场景。** 按原清单顺序从零编号，第 `i` 个选中位置用根种子 `26138000 + i`，末枚为 `26138959`。一枚只取一个核心和裁切，继承该位置的核心及背景类别，其余参数按种子重新抽样。把 5、6、7、8、9 各重复 192 次，按升序排好后用 NumPy `default_rng(42).permutation` 打乱一次，依次填入各位置。按[远加设计](design.md#第九轮远加训练样本)生成 1,920 个视图。训练前核对新母的根种子、母键及谱图摘要与旧训练、验证和已有开关清单无交叉。对盲测只查预留种子清单。留出 `26137000–26137063` 的全部 64 母及六种视图（384 张），包括 16 个压力母。任何挑战谱图、裁切或其衍生视图均不得参与训练、挑样、早停或定门限。[留出清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/manifest.json)
3. **训练前验收一次。** 保存“原排程位置、原母键和两张视图摘要 → 新根种子、实际母键和两张新摘要”的替换表。按每档线数列出母数，以及至少 5 条源同时活动且可定位的帧数和贡献母数，确认每档实际有这类监督。核对两视图的源 ID、背景及裁切一致，混合输入、标签和冻结特征逐视图对应。对换入视图从新混合谱重算 `decoded.npy`、`bands.npy` 中的对应特征和 `labels.pt` 对应行，其余复用 A 的输入。另存训练清单和缓存收据；整数排程及原辅助关联须与 A 同摘要，新内容记自己的摘要。母数、划分、制标、缓存或曝光不符时停在训练前，修正输入后再交验。[特征提取与训练入口](../../../scripts/direct_line_query_owner.py)
4. **复用 A 的训练过程。** 从第六轮 `exactly_one` 末步的同一初值启动，核对 SHA-256 `f5749cb4dea5dceb1e64a2f751639a34b9f06de3b133db66bbade49511d7564c`。沿用 A 的 32 槽、可训练参数、冻结特征提取器、双路输入、五项损失及原权重（`with_owner=False, score_aligned=False`）。种子 42、batch 8、AdamW 学习率 `1e-4`、原混合精度，共 8 轮，每轮 1,272 步。10,176 母每轮各出现一次，合计 81,408 次主视图、376 次原附带关态；其中恰有 7,680 次主视图换成新谱。按原序交替原始与邻线变幅视图。只评价第 10,176 步。对照直接读取 A 的已存输出。实录背景原生线附加掩膜仅可作双方相同的补充评分，训练沿用 A 的标签版本。[初值](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/step-10176/exactly_one.pt) · [A 实际更新与样本序列](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/A/training.json)
5. **先定原预算工作点，再开挑战评分。** 冻结原验证 4,640 母。只用其中完整标注的 2,160 母、552,960 帧，按原程序在误报 ≤28,002（每千帧 50.6402 点）下取真点最多的工作点；并列取误报较少，再并列取较高门限。A 复用 `0.2278100550174713`（实际 27,801 个误报）。实验臂独立定一次，全组沿用严格 `score > threshold` 和 ±0.75 Hz 一对一匹配。按 A 末步输出先锁住合成弱帧、实录注入弱帧与双中、孤立线的原命中键（母、帧、分量），再列两臂差集。原主表一并列总体命中、已知误报与孤立线重复。[原工作点和评分](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/A/result.json) · [A 输出摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/A/readout.json) · [工作点规则](../../../scripts/single_band_frame_detection.py)
6. **按固定分母作决定。** 在原 5–9 线挑战复用既有标签和共同可判帧键。先给全部活动可定位源匹配，再查核心两个源各自是否命中。门前用 32 个原始中心；门后用同一工作点留下的中心。对 38 帧列逐键得失、弱线命中和门后双中，对远加开弱全 12,288 帧列同源重复、其他已知误报及总数。附原两线／近移、关弱残点、至少五条都可定位时的全检出率，另列压力与回升。只依 [PRD 的三项停点](prd.md#第九轮等预算远加对照)决定是否保留新配方；本轮结束即登记结果，不追加种子、训练、比例或门限搜索。[原挑战逐母输出](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/evaluation.json) · [计分实现](../../../scripts/single_band_crowding_replay.py)

## 多线场景的最小对照

存量数据和大连原声的计数已完成。以下同母对照已在 64 个合成母场景执行，5–9 线组通过数据门槛，10–17 线组作为压力观察。第七轮 A 仍是正式参照。[多线执行与停点](CURRENT_STATE.md) · [缺口与目的](prd.md#第八轮后的缺口与下一步问题) · [实测依据与制标约定](design.md#线数与近邻拥挤度)

1. **为同一强弱对保留三个版本。** 原两线、增加远处伴线、保持相同总数只将一条伴线移近。后两者共用其余分量、强弱起伏、背景、噪声和裁切。只关弱线的配对沿用同一组伴线，补集仅针对原任务的可判开关帧。用已有种子机制抽样，配方里同时记录整段源数、每帧活动数、每帧可定位数和核心附近的第三源距离。训练与新增挑战按母种子、实录录音组划分，同母所有视图放同一侧。
2. **先让标注和评分支持拥挤场景。** 用一组同母样例分别核对第三线可分、两线共峰而第三线可见、关弱后第三线仍在。每个可定位源只能配一个报告，共峰区保留未知。若同一峰被当作两份真值，或关弱时把仍在的伴线记为虚警，先修正生产和评分，再评价模型。新增清单另存版本。原冻结入口会核对旧扩充集最高 9 源，对新清单按实际源数检查 32 槽容量，旧清单继续走原核验和二源评分。[冻结清单检查](../../../scripts/direct_line_query_control.py) · [当前渲染](../../../scripts/weak_line_single_band.py) · [当前开关评分](../../../scripts/direct_line_query_switch.py)
3. **先用冻结模型判断改数据有没有必要。** 在新增独立挑战上按原工作点回放 FLDNet、稠密 f＋H、A 和第八轮。核心弱线与双中在各版本共同可辨帧上逐键比较，同时列出因为加线而变得不可辨的帧、其覆盖率及贡献母数。分列门前双中心、门后双中、同源重复、关弱后残点与已知区虚警。控制总数再移近第三线能单独估计局部拥挤带来的差距。原完整标注主表的 28,002 点预算独立保留，新增挑战报告实际虚警，不在其上调阈值。
4. **停止与决策。** 若增加远线已造成共同可辨帧漏检，优先补足有标签的全带多线样本。若主要损失出现在同数近移，优先补局部重叠及开关监督。若变化主要是可辨覆盖率下降，按观测限制处理。若已可辨且门前有双中心、门后仍漏，回到报告分与独立分量归属。共同可辨母数不足则不作模型优劣判断。仅当新增挑战出现可归因的缺口时，才考虑在相同训练预算内换入相应数据，一次只改变一个因素。原主表继续按第八轮预设条件验收，逐键保护 82 个合成弱帧和 A 的 96 个实录双中，孤立线命中至少 8,106/8,114 并列差集。开关与 601 个回升事件单列。需要扩槽的依据是整段可归属轨迹的占用与遗漏，目前优先解决报分和数据覆盖。

## 第八轮执行计划

1. 复用第七轮 A 的末步权重和冻结输出作为对照。新臂从与 A 相同的第六轮初值训练，沿用同一数据顺序、seed 42、有效 batch 8、AdamW 1e−4、8 轮 10,176 次更新。共享已核验的 17,932 个冻结输入视图。此设计将额外训练预算和报告制标的作用分开。
2. 在一个训练小批核对输入、共同损失、改标位置和梯度。覆盖空场景、多源、共峰区间边界、强源留存和未知实录。前置核对通过再启动一臂正式训练，保留末步。
3. 复用完整验证与开关补集评分器，按[验收条件](prd.md#第八轮外报中心按观测制标)逐键比较。在此前锁定的 56 母 82 个困难训练帧回放末步，区分训练拟合和迁移。原测试封存。

## 第七轮执行计划

1. **锁定输入和起点。** 两臂复制同一组合，第六轮恰一残差为 `exactly_one.pt`（`f5749cb4…d7564c`），整槽权重取第三轮 B，报告底分取第四轮 ranking，骨干取原稠密 f＋H。用各自的权重清单、锁定的训练顺序和第六轮 `readout.json` 对齐母键、槽序及初始输出。沿用 9,600＋576 母、17,932 个不同视图（含 2,310 个谱形变化视图）和按录音隔离的训练与验证划分。开关训练 94 母 234 对帧，其中实录 23 母 63 对。独立开关补集与 140 个实录可见弱帧留到评分。[三轮 B](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/step-10176/SHA256SUMS) · [四轮底分](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/step-10176/SHA256SUMS) · [六轮残差](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/step-10176/SHA256SUMS) · [六轮读出](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/exactly_one/readout.json) · [训练顺序](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/protocol.json)
2. **用已核对的数据构造训练掩膜。** 从每个视图的源 ID、活动、真中心、可定位与归属标签，以及请求的谷前/谷后时段构造掩膜。保留空场景和实录未知带。下表仅计实录背景、每母一个 reference、弱线平台期两源活动、间距 1.5 至不足 3 Hz 且邻线功率更高的样本。双可定位按混合谱标签计。训练视图没有验证挑战另用的纯净谱条件。82 帧是自然组的标签分母，64 和 39 是旧槽给出的覆盖，选取训练样本时用标签与可靠锚。沿用这批母和原排程，优先让已标明却未报中的帧获得中心梯度。若将来补数据，优先选择训练侧强弱差较大且仍可辨的母场景，按独立母、录音和关弱留强对计数。[训练分母与统计规则](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-training-support-20261124a/summary.json)

   | 实录背景训练配方 | 母数 | 双可定位帧 | 两源各有候选组的帧 | 两个负责槽都有逐点正例 | 双可定位帧强弱差中位数 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | 自然抽样 | 355 | 82 | 64 | 39 帧 / 29 母 | 14.33 dB |
   | 定向可见双线 | 731 | 1,724 | 1,682 | 1,450 帧 / 457 母 | 2.63 dB |
   | 定向合并 | 354 | 211 | 201 | 153 帧 / 93 母 | 10.74 dB |

3. **接通可训练前向和监督。** 在 `DirectLineQuery` 加入可选的一次沿线精修，在现有训练入口增加本轮模式，保留第六轮回放入口。只可缓存两臂共同冻结的骨干特征、双路谱与静态真值。每次前向在线计算本臂的槽特征、最终中心、负责槽、同源候选组、正负掩膜及报告分。旧缓存只供初始核对。冻结骨干的前向可用 `no_grad`，query 及最终读出保留梯度。训练、导出、评分使用同一最终 `f1,z`，复用原评分器。[轨迹槽](../../../src/model/direct_line_query.py) · [局部取谱与恰一损失](../../../src/model/direct_line_report_exactly_one.py) · [训练入口](../../../scripts/direct_line_query_exactly_one.py) · [两臂公式与掩膜](design.md#第七轮设计)
4. **一次小批核对后正式训练。** 零初始化精修时复现旧中心、槽序、分数及 A/B 相同的基础损失。以可判双线、重复槽和已知开关核对唯一归属，在偏出容差的负责槽上检查真格位置梯度，在同源竞争帧检查报分梯度方向，在共峰、未知及空场景检查相应掩膜和有限损失。用同一前向验证两臂可训练参数集合相同，冻结骨干无梯度。输入或梯度不合预期时先修复。如果实际没有可贡献新增项的近邻母，报告缺失分母，止于训练前。随后两组各用新 AdamW，学习率 1e−4、seed 42、有效 batch 8，8 轮、10,176 次更新、81,408 次主视图和 376 次附带关态曝光，各取末步。记录实际母序、有效源/事件、位置拉回与同源竞争的贡献帧和母数，实录自然组单列。复用同一数据，真值只走损失和评分路径。[原训练预算](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/training.json) · [运行登记规则](../../spec/engineering/experiment-runtime.md)
5. **一次冻结验证并交付。** 共同主表列第六轮恰一、A、B，按原验证清单实录 natural 组的 `event.visible` 锁定 140 个母键与帧号组成的键。逐帧分别用门限前全部带内中心和门限后报点一对一匹配两个已知分量。给出命中弱线、强线、两线同时命中的帧数和逐键差集。已有 FLDNet 的 67/140 列在弱线命中栏，稠密 f＋H 的 134/140 同时适用于弱线命中和双中。附实际总体命中与误报、孤立线命中及重复、开关结果和 601 个谷后结局，实录原生未知带沿用原掩膜。113,445 个双线可判帧另列各臂双中数，并在第六轮恰一、A、B 共同双中的帧上比较重复，给出交集大小。结果按预登记停点写回本任务检查点。[已冻结基线的验证栏](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-fldnet-budget-switch-validation-20261123a/main-table.json) · [140 帧取法](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-boundaries-20261124a/source/ceilings.py) · [停点](prd.md#第七轮验收) · [全局工作点](../../../scripts/single_band_frame_detection.py) · [双源评分](../../../scripts/direct_line_query_switch.py) · [谷前选槽与回升](../../../src/metrics/weak_line_recovery.py)

## 第六轮执行计划

1. **锁定第五轮同帧参照。** 使用[末步 frame.pt 校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/step-10176/SHA256SUMS)、[原工作点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/frame/result.json)和[冻结读出收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/frame/readout.json)。全精度门限为 `0.9764482975006104`，原始分数在 node09 同一运行的 `frame/readout.npz`。从[第五轮训练前名单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/protection.json)的 `hits` 减去[同帧结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/comparison.json)中 `outcomes.frame.protected` 对应的 `lost`，再并入 `new`。据此锁定 70 个合成近邻弱源键和 84,222 个双中帧键，并与冻结中心、原验证清单复核。权重、母序、分母或参照不符时先停在输入核对。
2. **两组只准备一份谱形与训练标签。** 复用[原训练清单、录音划分及视图顺序](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/protocol.json)。按[第六轮设计](design.md#第六轮设计)用同一冻结前向提取沿轨迹的谱形，两组逐位共用槽序、中心、谱形和逐点掩膜。用一个小批核对初始分复现第五轮，关弱留强、开弱报双、共峰缺测均按表入组。核对两个槽抢同一源时重复高分会受罚、两个独立源各报一次不互罚、未知位置零梯度；记录合成和实录各有多少母、帧有有效集合项及多少可辨源缺候选。若整个训练清单没有能产生新增监督的组，记录原因并停在预检。独立验证开关对和保护名单只用于评分。
3. **一次成对训练。** 同一初值复制两份同帧报告头，冻结骨干、32 个轨迹槽及其片内身份、逐帧三态和连续中心。沿用 seed 42、9,600＋576 训练母、batch 8、AdamW 学习率 1e-4，每组 8 轮、10,176 次更新、81,408 次主视图和 376 次附带关态曝光。共用按母加权、数据顺序与末步选取。记录每组实际用到的母数、训练顺序摘要、损失和末步权重。[第五轮训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/training.json) · [运行约束](../../spec/engineering/experiment-runtime.md)
4. **一次冻结验证。** 各组按[原工作点选择](../../../scripts/single_band_frame_detection.py)出分。以 113,445 个两源均可判帧为全集，模型 M 的双中帧集合记作 `S_M`。沿用[双中判定](../../../scripts/direct_line_query_switch.py)，在该帧两个不同报告已分别匹配两源后，对任一已匹配源容差内其余已知报告计重复，同一额外报告只计一次。评分频带内、匹配容差外的已知误报只进总体虚警。分别列出各自双中帧数、这些帧上的重复点数和实际总误报。再取 `K = S_第五轮 ∩ S_逐点 ∩ S_恰一`，只在 K 上对三方重算重复点，报 K 帧数、各自点数和两组之差。相对原 84,222 帧另列保住、失守、新增，不能把失守帧当作零重复收益。随后逐键核对 70/70，报实录注入命中 / 140 及贡献母、录音。最后用[原回升评分](../../../src/metrics/weak_line_recovery.py)按槽号单列 601 件及四锚 578 件的结局和谷前选槽数。[按预登记判定并结束](prd.md#第六轮验收)

## 第五轮执行计划（已执行）

1. **锁定参照和原命中名单。** 冻结第三轮 B 的骨干、32 槽与中心，共同报告起点取第四轮末步 `ranking.pt`（SHA-256 `d9476ed1…8bf5c76`）。从第四轮 node09 运行目录的 `ranking/direct-rows.json` 取原合成弱帧和孤立线命中键（母键、帧、源 ID）。双线原名单用同目录 `readout.npz`、保存的全精度工作点和原验证真值，按 `two_hits` 的两源一对一布尔结果，在求和前保存母键和帧号。核对 64、8,100、73,700 个唯一键及 21,090 个重复点，锁定名单用于评分。[权重校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/step-10176/SHA256SUMS) · [冻结输出校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/ranking/readout.json) · [双线评分](../../../scripts/direct_line_query_switch.py)
2. **两组只备一份输入。** 沿用第四轮清单、按录音划分、训练视图次序和尺度。复用已校验的 `feature.npy` 与 `masks.npy`。训练缓存未保存的预测中心和中心处谱特征，由同一冻结前向按原视图顺序一次提取，两组共用。在同一小批核对两组初始分数复现原排序头，中心、槽序、掩膜逐项一致。另用非零残差测试权重，只扰动读出入口的其他槽，本槽组所查槽的分数应保持相同，同帧组可响应。测试后从相同零残差起点训练。[训练清单与顺序](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/protocol.json) · [缓存校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/feature-receipt.json) · [第四轮执行代码归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/source/scripts/direct_line_query_ranking.py)
3. **一次两组对照。** 训练集 9,600＋576 个独立母，seed 42，有效 batch 8，AdamW 学习率 1e-4。两组各用新优化器，只更新设计中的报告层残差分支。8 轮共 10,176 次更新、81,408 次主视图曝光，加相同排程的 376 次附带关态曝光。每视图分别平均已知正负例，有附带视图时两视图等权归回原母，再按母平均。两组均取末步。新运行目录独立于第四轮，按原约定登记命令、输入、权重和训练曝光摘要。[已有训练预算](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/training.json) · [运行约束](../../spec/engineering/experiment-runtime.md)
4. **一次冻结验收。** 对齐 4,640 个验证母的顺序、32 个槽号及中心。按原评分器在虚警上限内取总体命中最多的工作点，并列时依次取虚警较少、门限较高者。两组分别锁定后用于所有子组。交付第四轮参照、本槽组、同帧组三列，列实际虚警、重复及相对两种参照的差值，三份保护名单分别列保留、失守、新增和失守键。实录注入按已知弱线单列，测试集保持封存。输入、掩膜或分母有出入先纠正口径。按[第五轮停止条件](prd.md)判定并结束。

## 第四轮执行计划（已执行）

1. **锁定第三轮 B。** 复用末步权重 `99e42d21…7b363`、训练及验证清单和独立补集。只复查新接口能读到 B 的 96 维逐槽逐帧特征、未过门限的中心、原报告 logit 和对应掩膜。用一小批确认抽出的原报告头能复现 B 的分数与报点。第三轮已有的训练、导出及整套冻结复核直接复用。[末步权重校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/step-10176/SHA256SUMS) · [训练对照与独立补集的身份](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/label-audit.json)
2. **先用冻结 B 查一次增益敏感性。** 在训练开关母的 reference 谱上，先逐母取全谱幅度中位数，再取组中位数，以合成组与实录组之比作为一个固定增益。只对实录训练配对的两张原始混合谱同乘该值，再走原双路预处理。同母同帧对比原尺度与改尺度时的候选覆盖、强弱中心分数、关态残点分数及过门结果。精确门限读取 B 的结果文件（约 0.98615）。频率、相对强弱和信噪比均相同。结果只标注对尺度的敏感性，两臂正式比较均使用原尺度。[冻结工作点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/result.json)
3. **一次共享特征的报告头对照。** 从 B 的同一组线性报告权重复制两份，每臂只更新 96 个权重和 1 个偏置。骨干、query、中心、存在与状态、运行统计全部冻结。两臂同用 9,600＋576 个训练母、原 seed 42 母序、AdamW 1e-4、有效 batch 8、8 轮共 10,176 次更新，均取末步。在原排程遇到已审核的 reference 时，同步取同母 off，各自前向后共享冻结特征。两臂的逐点损失都先在这两个视图间取均值，再按母平均。其余主视图沿用原排程。只有配对臂增加[开关分差项](design.md)。锁定原 81,408 个主视图的顺序及附带 off 的键和次数。两臂分别记录相同的实际曝光，附带视图归回原母。94 个训练母、234 对审计帧是可用上限，按背景列出实际支持排序的母／帧、已空弱带和缺中心等跳过原因。全训练集无有效配对时停在取样核对。
4. **一次冻结评价。** 所有候选频率、槽号和样本顺序与 B 对齐。每臂只在完整标注验证上取一个同预算工作点，原样用于 4,640 母、独立 181 对及回升评分。按母列差集，实录按录音汇总。另在两臂相同的无歧义帧上，看开弱、开强、关强三个必需中心的最低分能否高过关态弱带残点的最高分，另计缺中心与关态已空的帧。这个原分顺序只作诊断，正式成功始终以全部 181 对和各臂冻结门限计算。输入或掩膜错配先修正，再按[任务书中的停点](prd.md)交付。分组调阈、换检查点、三态删头对照和盲测均不在本轮。[开关逐对评分](../../../scripts/direct_line_query_switch.py) · [固定误报预算评分](../../../scripts/single_band_frame_detection.py)

## 第三轮开关 A/B 的原执行计划（已完成）

1. **锁定对照。** A 取已归档的 32 槽末步。B 复用相同的公共参数初始化与骨干、双路输入、32 槽、96 维三层解码、seed 42、AdamW 1e-4、有效 batch 8。9,600 个原训练母加 576 个训练补集母，八轮每母每轮一个视图，81,408 次曝光、10,176 次更新，比较末步。94 个训练开关母的 234 对帧用于给原训练视图制标，不重复计作新母或额外训练预算。冻结验证 4,640 母，按原母和录音划分。独立开关补集只作评价。
2. **一次边界检查。** 同批包含空片、展宽、可辨双峰、弱关强留、共享峰和回升。核对一源一槽、关弱时强中心仍有梯度、未决中心屏蔽、回升沿用原槽、实录未知区域忽略。确认训练与推理的数据边界，以及一个槽的报告分下降不会从其他槽的可定位标签中删除真线。
3. **一次训练、一次评价。** 每臂在原完整标注验证集用同一评分函数和 28,002 点上限选一个门限，锁定后用于所有子组、181 对和回升。补集两视图分别独立前向，再按物理 ID 配对计分。用原验证标签做公平主表；新标签在训练与开关评价中使用。两项分母各自保留，实录只给已知注入归属打分。按母列配对得失，实录按录音汇总。
4. **按三张表收口。** 开关逐对成败及错误类别、同预算逐帧检测与重复、601/578 回升及假轨迹依次列出。按原 PRD 判定，同时列 FLDNet、稠密 f＋H 的同口径参考。训练与冻结验证均已结束，实录注入零报，主假设未通过。[第三轮结果](CURRENT_STATE.md)

## 第二轮执行计划（已完成）

### 1. 锁定数据和对照

沿用首轮冻结的骨干、9,600＋576 个训练母、4,640 个验证母及按录音分开的划分。固定回放取原 16 个合成单线母、16 个实录单注入母的 reference 视图。另锁补集中全部 144 个 7–9 源母的 reference 视图。这两份名单专用于诊断训练拟合。[原冻结登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/frozen.json) · [原回放名单及分数](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-fit-review-20261123a/training-probe.json)

### 2. 把上限接到整个流程

将模型配置 `num_queries=32` 与真值源数分开。按样本真实源数填掩膜，对 32×有效源数的代价矩阵配对，支持零源。片内已知物理 ID 数超过上限时显式报错。按配置更新预检选样、导出形状、训练步数和末步权重路径，兼容历史九槽产物。[模型入口](../../../src/model/direct_line_query.py) · [数据、训练与导出入口](../../../scripts/direct_line_query_control.py)

做一次小批边界检查，覆盖空片、展宽单线、可辨双线、九源、合并与关断。核对空槽负例、实录未知整槽的存在损失屏蔽、未决帧中心零梯度、回升沿用谷前槽、严格门限的零／单／多槽输出和有限前后向。记录实际可训练参数量及峰值显存。按视图加载本身的区间及关断标签。[开关训练审计](../archive/2026-11/11-23-weak-presence-localizable-center/CURRENT_STATE.md)

### 3. 一次扩容训练

- 新头从种子 42 初始化，骨干冻结且处于 eval。AdamW 1e-4，有效 batch 8，训练 **8 个完整轮次**。每轮连续使用同一个随机数生成器打乱母键，每母取一个视图，第 e 轮取 `views[e % len(views)]`（e 从 0 起）。合计 **81,408 次视图曝光，10,176 次有效更新**，实际为 10,176 个独立母、17,932 份不同视图。[现有两轮采样器](../../../scripts/single_band_scale_train.py)
- 已复算有序训练流的 SHA-256。前 19,200 项为 `f2092a95ac60ef43b812952f08bde52c8b6d7279b600d5b545c0af797ba7317b`，全程为 `83b36b12524165a68cc8270288ca88668dfc8a76fa0bc607030af7bbe2feb4c9`。两份输入清单按原始顺序拼接。每轮分背景统计匹配正槽、已知空槽、局部负例、忽略槽及三态的有效数。
- 使用独立运行根，登记 GPU、耗时、显存、配置与模型摘要。若需分微批累积梯度，保持母序、有效批量、各损失分母与更新数。[运行约束](../../spec/engineering/experiment-runtime.md)

### 4. 用训练样本判断拟合

同一进程在第 2,400 步、末步保存固定 32 个训练母的原分。先看真值附近是否有中心，再比较几何配对槽与其余槽的存在分、可定位分、联合分。此诊断只按中心误差配对，独立检查训练时学到的置信度排序。中途读数仅作对照，统一使用末步权重。

末步验证得到唯一阈值后，用已保存的训练输出回算以下三项。只下降损失或仅恢复少数帧，都应报告实际拟合程度。

| 训练诊断 | 分母与读数 |
|---|---|
| 合成单线 | 1,637 个有效帧中，恰好报一条且命中、漏报、重复各多少。九槽原来命中 0 帧。 |
| 实录单注入 | 1,449 个有效帧中已知注入线的命中数（九槽为 1,250）。在总计 4,096 帧中给出 0–32 个报点的频数及满槽比例（九槽为 100%），逐片另记实际启用的不同槽数。 |
| 合成多源 | 末步回放 144 个训练母，按 7／8／9 个已知源分别给出可靠源帧一对一命中、每帧报线数与可定位真源数。 |

合成单线仍零报或实录回放仍逐帧满槽，判本轮激活机制仍未学会。训练行为改善而正式验收失守时，分开报告训练拟合收益与验证缺口。

### 5. 一次冻结验证，按预登记停下

末步对 4,640 母一次导出中心、槽 ID、e、三态和联合分。只按 2,160 个完整标注母，在预算内取总体命中最多的 τ，同分依次取较少误报、较高阈值。各子组及训练回放共用此 τ。[原评分器](../../../scripts/single_band_frame_detection.py)

按 PRD 给出保护名单差集、空片和孤立线报点、两类近邻的门前覆盖与过门损失、2,480 个实录母按已知注入数分列的逐帧报点数直方图、满槽比例和每片启用轨迹数、601／578 个回升事件及假轨迹。实录只评价已知注入目标，整组仍满槽单列为激活失守。输入摘要、掩膜或评分分母对不上时停在该环节。一次训练与验证后交接，独立测试集和大连原生录音继续封存。[检测与归属验收](prd.md)

<details>
<summary>已执行的九槽首轮计划及归档入口</summary>


1. **锁输入与基线。** 使用原 9,600 个训练母及既有 576 个独立 0–9 源补集，复用[两个训练清单摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a/fit/training.json)和短段训练视图顺序，保持按母及录音划分。锁定[保护身份与事件键](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-track-query-20261123a/validation/a-lock.json)和[基线主表](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-fldnet-budget-switch-validation-20261123a/main-table.json)，沿用历史结果。新头使用预训练骨干和多源补集，报告同协议系统对照；不能把全部差值单独归因给监督方式。
2. **接入并做一次边界检查。** 按[前向与监督合同](design.md)实现。入口可复用[稠密骨干特征](../../../src/model/single_band_dense_hann.py)、[变长样本读取](../../../scripts/observed_tracklet_control.py)、[已审核关断加载](../../../scripts/dense_track_query_control.py)和[状态标签先例](../../../src/model/dense_track_query.py)。从已有数据取空、单、九源、合并回升及未知背景样本，检查空槽负例、不可定位帧中心零梯度、回升仍用同一配对、损失有限。确认推理只需混合谱，旧过门点为空仍可计算中心。记录实际输出形状与可训练参数量。
3. **一次正式拟合。** 按[运行约束](../../spec/engineering/experiment-runtime.md)登记源码、清单、资源及防重启标记。seed 42、batch 8、2,400 批、取末步，沿用短段头 AdamW 学习率 1e-4。记录实例、状态、中心各自有效分母，分开实录注入和纯合成。执行时用本任务一份检查点记录终态、耗时及产物摘要。
4. **一个工作点，一次冻结验证。** 保存末步原始分数，复用[逐帧评分与工作点选择](../../../scripts/single_band_frame_detection.py)：只按完整标注验证集的共同误报预算取总体命中最多的阈值，同分沿用原函数排序；全部子组使用同一阈值。按 [PRD](prd.md) 交付主表、实际误报点、总体命中、保护名单差集及停止结论。用[原回升评分](../../../src/metrics/weak_line_recovery.py)直接评槽 ID，报 601 个事件及固定四锚子集 578 个的结果。只从已有输出画必要案例，按[根目录约定](../../../AGENTS.md)提供全 256×256 谱图和局部放大。

</details>
