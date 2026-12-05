# exp_lite 四模块基线审计

2026-12-05。目标基线为远端 `codex/line-motion-correspondence` 的 `d1948aa032e948d0b45c06cf5da6b807279f33bb`。审计在基于该提交的隔离检出完成。科学基线为 12 月 4 日全量联合训练末步 **10,176**，冻结骨干第七轮 A 是已有的同排程对照。[四模块图](../docs/figures/exp_lite_four_module_architecture.svg) · [Trellis 任务](../.trellis/tasks/12-05-four-module-a2-framework/CURRENT_STATE.md)

## 真实前向和张量

训练入口为 `scripts.direct_line_query_full`。它先通过 `owner.model_setup → context.load_start → ranking.load_model → load_detector` 恢复原 A2 和共同 query 初值，再组成 `ModuleDict(backbone, query)`。原模型 YAML 的默认项为 `full`，实际稠密检测骨干的构造入口明确覆盖成 **A2**。全量在此表示联合优化范围。“论文结构”与“训练臂”分开命名。[联合入口](../scripts/direct_line_query_full.py#L25-L45) · [共同初始化](../scripts/direct_line_query_owner.py#L94-L109) · [A2 构造覆盖](../scripts/single_band_four_arms.py#L27-L36) · [原配置](../config/model/bi_eg_traj_lg.yaml)

符号 `B` 为本次批大小。主批为 8，同母关态可作为额外视图。模型频带 30–285 Hz，时间窗和帧移均为 1 秒，频格 1 Hz。输入为原生 Hann 幅度谱 `[B,1,256,256]`。前向中无标签、源身份或真值输入。

| 论文模块 | 实际调用与张量 |
| --- | --- |
| 1. Line-aware Feature Encoding | `PhysicsInputAdapter` 生成 raw + OTA equalized `[B,2,256,256]`。raw 保持原幅度，equalized 分支按配置 detach。`NarrowbandRidgeEncoder` 输出 L1–L5，依次是 `[B,32,256,256]`、`[B,64,128,256]`、`[B,128,64,128]`、`[B,256,32,64]`、`[B,512,16,32]`。 |
| 2. Line-motion Correspondence | `TrajectoryCorrelation` 从 L3 产生归一化 Q/K，各 `[B,32,64,128]`。候选相关与边界掩码为 `[B,4,7,64,128]`，内部将 lag/offset 展平至 `[B,28,64,128]` 编码，传给 mixer 的 offset logits 展回 `[B,4,7,64,128]`，confidence 为 `[B,1,64,128]`。 |
| 3. Correspondence-guided Aggregation & Decoding | `TrajectoryAlignedMixer` 对 L3 作 Drift 和紧凑 value 投影，以有效 offset 分布对齐，再融合 lag 上下文。短时卷积、双向长时 ConvSSM 和由 confidence 调节的有界残差产出 `[B,128,64,128]`。它替换 L3 skip。L5 作 bottleneck，L4／对齐 L3／L2／L1 作 skips，`PlainUNetDecoder` 恢复 `[B,32,256,256]`。 |
| 4. Query-based Line Trajectory Readout | `RefinedLineQuery` 调 `DirectLineQuery`。投影和位置编码得到 `[B,256,256,96]` tokens，池化获得 `[B,1024,96]` 的 clip 内上下文，32 槽得到 `[B,32,256,96]` 的逐帧 latent。第一次中心读取用于在 raw/equalized 上取局部时频 profile 并精修 latent，第二次中心读取用于报告。频格 logits 与 offset 均为 `[B,32,256,256]`，逐帧状态 `[B,32,256,3]`，逐帧报告 logit `[B,32,256]`，槽级 existence `[B,32]`。 |

L3 中的 lag 为 `[1,2,4,8]`，正 lag 读取未来，在输入网格约对应 4、8、16、32 秒。offset 为 `[-3,-2,-1,0,1,2,3]`，正值读取更高频，L3 每格对应 2 Hz。有效性掩码在归一化前后排除越界候选，整组无有效支持时 aligned context 归零。A2 的有界局部时序实现允许双向上下文，论文定位到离线二维谱图的跨帧证据利用。[输入适配](../src/module/PGLGNet.py#L140-L180) · [编码器](../src/module/blocks/ridge_encoder.py#L297-L313) · [对应](../src/module/blocks/trajectory_correlation.py#L132-L201) · [对齐](../src/module/blocks/trajectory_aligned_mixer.py#L187-L232) · [聚合](../src/module/blocks/trajectory_aligned_mixer.py#L301-L348) · [主骨干](../src/model/BiEGTrajLGNet.py#L425-L536) · [解码](../src/module/blocks/plain_unet_decoder.py#L22-L43) · [query](../src/model/direct_line_query.py#L18-L93) · [精修和报告](../src/model/direct_line_query_owner.py#L17-L46)

从最终中心 logits 取频格 argmax 加该格亚格 offset，裁剪到 30–285 Hz。状态可读为 locatable、unresolved、off。该版 `source_report=True` 的工作点由 `sigmoid(report)` 严格大于冻结门限决定，状态保留为独立输出。[验证门控](../scripts/direct_line_query_control.py#L388-L407)

## 激活范围与精简优先级

| 路径 | A2 基线状态 | 处理决定 |
| --- | --- | --- |
| encoder、correlation、mixer、PlainUNetDecoder、32 槽 query、base report、频谱报告残差、refine | 参与主路，8 个参数组全部更新。外层 `requires_grad_(True)` 也解冻了包装内原先冻结的 base report。首步 11,961,802 个可训练参数、377 个梯度张量有实际更新。 | 保留数值路径。 |
| `TrajectoryMemory`、`RelationGatedRestore`、thin decoder/head、A2S null correspondence | A2 memory 是无参数的禁用壳，restore 列表为空，选用普通 U-Net；A2S 为独立变体。query 内池化的 clip 内上下文是模块 4 的计算。 | 从主图移出旁路，保留历史配置及可调用代码。 |
| legacy seg、ridge，原 dense f+H | seg/ridge 当前仍在骨干生成辅助输出，训练入口冻结这些头，query 只读 decoder features。原 dense 读头用于旧检测或诊断，从未进入全量 `ModuleDict` 主路。 | 审核专用路径能否跳过未消费的计算，保留默认 `forward`、老检查点参数名和依赖辅助输出的调用。 |
| 第二次 `input_adapter` 与未消费的统计 | 当前骨干和 query 包装分别调用一次同配置 adapter。对应和 mixer 也产出诊断项。 | 先验证共享适配结果逐值相同，再可考虑只算一次。逐项检查输出依赖、副作用后才考虑省略诊断。 |
| correlation/offset 辅助损失 | 实际 A2 配置关闭。alignment 权重仍构成 query 主路。 | 保留权重、掩码和几何，辅助诊断与训练目标分别记录。 |

证据锚点：[变体计划与构造](../src/model/BiEGTrajLGNet.py#L121-L154) · [禁用 memory 无参数](../src/module/blocks/trajectory_memory.py#L51-L59) · [首步训练审计](../evidence/direct-line-query-full-20261204a/first-step.json) · [保守实施顺序](../.trellis/tasks/12-05-four-module-a2-framework/implement.md)

## 五项损失和有效分母

`losses_by_view(..., with_owner=False)` 的五项直接求和。匹配先从可依赖的前段或共同锚作一对一分配，再给剩余可分配对象使用可靠回退锚。全量训练采用实际 `source_report=True` 的 `independent_sources` 可靠定位口径：活动源需有形状或已审计/可归属依据，实测混合峰距源不超过 0.75 Hz，邻源不能共享该峰或独占频带，且来源有审计依据或前后各至少两枚可信锚。物理 on/off、观测 unknown、定位可信度和报告标签分别由各层掩码表达。

| 损失 | 监督和内层有效分母 |
| --- | --- |
| Existence | 槽级 BCE。分配槽和可监督空槽分别平均再相加。只有已匹配数量覆盖 present，且原生背景无未知标注，空槽才能作为负例。 |
| State | 已分配源中，可信活动置 LOCATABLE，活动但不可靠且由前后锚夹住、区间有独立可信邻线时置 UNRESOLVED，经审计真实关断置 OFF。其他 unknown 与原生冲突区为 ignore。每源对有效帧平均，再对视图内有支持的源平均。 |
| Center | 每个可信活动源帧监督目标频格交叉熵和目标格 offset L1。内层先算有效帧的源均值，再算有效源的视图均值。 |
| Report | 报告 BCE 正负各按有效槽×帧平均后相加。负例依次区分经审计关态、重复、错邻和已知背景，歧义区和未知原生背景遵循屏蔽。 |
| Exactly-one | 在可独占归属的同源同帧竞争组约束只报一次。多槽组或没有正 BCE 的单槽组提供监督。同帧有效组平均，再按视图内有支持的帧平均。 |

外层五项分别按原有效母平均，附带关态与同母主视图先按本项有效性合并。空分母沿用 clamp 保护。归档曝光为 81,408 个主视图与 376 个附带关态视图，既有训练清单为 17,932 个不同视图。各项在整个训练期累计有效帧、源或槽的总数未归档。第一个成功更新的五项依次约为 0.1331、0.2812、0.3668、0.2079、0.3030。[训练求和](../scripts/direct_line_query_full.py#L121-L146) · [五项逐视图计算](../src/model/direct_line_query_owner.py#L149-L181) · [位置、状态和报告掩码](../src/model/direct_line_query.py#L133-L284) · [同源报告](../src/model/direct_line_report_exactly_one.py#L50-L87) · [按母归约](../scripts/direct_line_query_exactly_one.py#L225-L232)

## 冻结预测与评分对账

复用节点 09 原 `full/readout.npz` 与 `full/switch.npz`，实际读取并核验 SHA。联合末步、仓库四份轻量摘要和 GPFS 验证归档六份 JSON 校验通过。原 frame scorer 与 switch scorer 从第七轮归档重新核验 SHA。将仓库 `comparison-summary.json` 全部字段与原 `comparison.json` 对账，验证主表、近邻逐键交集得失计数、公共双中分母和开关配对区间一致。本轮做的是冻结产物回读及摘要复核。原评分恢复记录为 complete/0，本轮未重跑推理或逐帧 scorer。[原结果及校验入口](../evidence/direct-line-query-full-20261204a/README.md) · [预测、scorer 和 checkpoint 完整摘要](../evidence/direct-line-query-full-20261204a/run-manifest.json) · [GPFS 原评分归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/validation)

回读时以运行清单的 `validation.main.prediction_sha256` 和 `validation.switch.prediction_sha256` 核对节点 09 上的两份 NPZ。两份比较 JSON 直接对比 `outcomes`、`common_doubles`、`doubles_denominator`，将原 `changes` 的 retained/lost/new 列表计数后比对 `near_hit_changes`，最后逐项比较原 `switch_paired` 在轻量版保留的差值、区间、分母及得失。模型来源、两个评分器的路径与摘要均从同一清单读取。

| 冻结开发指标 | 第七轮 A | 12-04 联合训练 |
| --- | ---: | ---: |
| 全局工作点 | 0.227810 | 0.557335 |
| 完整标注命中 / 235,004 | 233,067 | 234,791 |
| 已知区误报点 / 上限 28,002 | 27,801 | 27,780 |
| 空场景误报点 / 16,384 帧 | 866 | 3,459 |
| 合成近邻双中 / 84 | 82 | 84 |
| 实录背景注入近邻，弱线命中 / 140 | 102 | 127 |
| 实录背景注入，门前双中心 / 门后双中 / 140 | 124 / 96 | 140 / 125 |
| 孤立线命中 / 8,114 | 8,106 | 8,103 |
| 同源重复点，已知区 / 孤立线 | 9,378 / 7,039 | 44 / 0 |
| 601 回升事件，接对 / 错接邻线 / 丢失 / 弃报 | 276 / 28 / 99 / 198 | 523 / 0 / 39 / 39 |
| 合成开关，整对成功 / 关后残点帧 / 83 | 14 / 67 | 4 / 79 |
| 实录背景注入开关，整对成功 / 关后残点帧 / 98 | 36 / 58 | 22 / 76 |

开关整对成功差为合成 **−12.0 个百分点**（95% 区间 −22.6 至 −2.2，41 母）和实录背景注入 **−14.3 个百分点**（−28.9 至 0.0，23 录音单位）。主表的已知区误报和空场景分布同时报告。原生未标注频峰不进入已知虚警或真值计数。[冻结汇总](../evidence/direct-line-query-full-20261204a/comparison-summary.json)

自然实录诊断仍保留为独立证据。大连 `ship2.wav` 的 224–248 秒，早期 207 Hz 局部脊峰两版均 18/24，固定旧稠密读头在两版 decoder 特征上为 24/24 与 0/24。首轮 query 候选为 5/24 与 0/24，最终报点为 3/24 与 0/24。换接检查提示 decoder 特征变化已经足以影响选中心。固定读头的迁移结果及实录弱线可见性用于定位阶段，现有证据尚不能归因到 correlation、mixer 或 decoder 的某一个算子。[自然实录案例](../evidence/yellow-sea-measured-cases-20261205/README.md#ship2wav-的-2068--2108-hz-近邻线) · [同输入两版诊断](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/ship2-backbone-stage-20261205.GVadrM/ship2-stage-diagnostics.json)
