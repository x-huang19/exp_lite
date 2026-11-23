# 执行检查点

## 2026-11-19 冻结 B 的三次开发集诊断

三项任务均已完成。结论是保留冻结 B 和格中点频率读数。下表按执行顺序列出决定；每项记录均包含评分分母、归档位置和结果校验值。

| 问题 | 验证结果 | 决定 |
| --- | --- | --- |
| [关闭单个时滞，能否救回弱线？](../11-19-weak-line-lag-selection/implement.md) | 120 个近邻低谷母场景中，B 命中 3,829/3,871 帧。分别关闭一个时滞，每次救回的弱帧至多来自一个母场景。关 16 秒时救回 2 帧、新漏 10 帧。 | 停在冻结诊断，保留同频时序基线。 |
| [同一批候选峰，频率怎样读最准？](../11-19-weak-line-frequency-readout/implement.md) | 近邻低谷命中帧的母场景等权 MAE 为整数格 0.498 Hz、格中点 0.276 Hz、三点插值含回退 0.381 Hz；中点在九个条件与阶段组合中均最低。 | 取 `k+0.5 Hz`。两种简单修正均未显示达到预设模型门槛的额外近邻误差。 |
| [边界上的两条线为何难以分别检出？](../11-19-adjacent-line-resolvability/implement.md) | 109 个母场景、3,553 个共有帧。清楚近邻严格双命中 99.04%，边界全组 17.80%；同母同帧改变参考位置与容差，差距最多变动 0.41 个百分点。两边都净谱清楚且标签隔格的交集仅 6 场景、19 帧，边界 4 帧漏峰均来自同一场景。 | 按预设条件结题，现有样本不足以支持改模型。 |

三项比较沿用验证阈值 0.6703 和原低谷帧归属。大体积缓存及权重在 GPFS 的项目 `runs/` 归档；直接操作归档时以各任务的 SHA256 和终态为准。[相关文献与场景选择](../../../../../docs/design/lofar_segmentation_research_directions_20261119.md)

**2026-11-19 文献方案可行性复核。** 分支已快进至 `0aab52b`，新增[文献报告](../../../../../docs/design/weak_line_detection_literature_and_modeling_20261119.md)。核对在线 B 的运行配置、当前 A2 融合路径及冻结白噪逐母场景归档，仅做静态审查与已有预测计数。B 的同频读取已含可学习时滞权重和整格残差置信度。拟议增量可复用浅层特征，但需单独验证逐时滞谱形信息的贡献。原 mixer 在收到零上下文时仍把当前特征送入时序卷积；比较窄带无选择与窄带有选择两臂时，需共用投影、残差尺度和融合路径，并验证全关及窗口外时滞的零增量语义。

由 `continuity_online_a40_eval_20261118/B_per_master.json` 复算，B 在 360 个白噪可分辨近邻母场景的 11,467 个弱帧中漏 171 帧，集中于 21 个母场景。同母孤立命中而近邻漏检 95 帧，反向 47 帧，两种条件均漏 76 帧。局部误警像素/有效负像素在孤立为 1,110/125,947，近邻为 1,324/115,589，这是汇总计数，正式 FAR 保持母场景等权。下一决策依据是开发样本中误警相对强线的位置、包络阶段及对单个时滞的敏感性。原归档保有逐弱帧命中误差与汇总计数，全图分数或曲线需对预定样本用冻结权重重放。只在同误警预算下存在可改善的局部错误时进入匹配消融，确认结果另用新母场景与独立训练种子。本次无新推理或训练。

背景配对补充评价已完成，详见[报告](CONTINUITY_BACKGROUND_PAIRED_20261118.md)。360 个冻结母场景的源分量、包络、轨迹、标签及掩膜在三个背景下逐位一致，白噪近邻和 H0 逐位重放，弱段局部 1 Hz SNR 最大目标误差小于 0.00001 dB。沿用 B 0.6703/C 0.6813 及末轮权重，有色近邻弱召回 C−B +0.357 pp（95% CI −0.279～+1.139），非平稳 −0.041 pp（−0.748～+0.707）。两臂的近邻全图 FAR 较白噪均增加。两种新背景 H0 均为 B 4/360、C 0/360 场景告警。未重训或重校准。

唯一运行 PID/PGID 570964，podID4 node09 root，基准 `64b7595`，2026-11-18T15:10:28+00:00 启动，使用 A100 GPU2 和本地 overlay `/tmp/el_motion_background_eval_20261118`。约 4 分钟完成，退出码 0。GPFS 归档 `runs/motion_correspondence_20261104/continuity_background_a100_eval_20261118` 保留命令、日志、数据审计及四份逐母场景结果。配对汇总 SHA256 `8ea56be655e054539957cbf5d87e8c306c73742fb738f7c9696794f49b3086dc`。7 项仿真器与配对评分回归通过。DO_NOT_RELAUNCH: YES。

在线 B/C 冻结独立评价已完成。A40 controller 422104 终态 complete，val 960 窗共 45,995,544 有效负像素，阈值 B 0.6703/C 0.6813；独立 test 360 母场景、4344 窗，两臂输入/标签/掩膜哈希一致。可分辨近邻弱召回 98.53%/98.39%，C−B −0.15 pp（95% CI −0.65～+0.41），共同命中弱帧 MAE 0.5374/0.5399 Hz；交叉压力可归属召回 C−B −1.62 pp（−2.31～−0.93）。H0 B 2/360 场景、21/35,389,440 负像素，C 为零。固定机制样例 45/48 查询零偏移已覆盖同线格，额外 3 个动态格可覆盖，证据不足选择模型增量。只支持本次冻结白噪合成条件。报告 `CONTINUITY_ONLINE_BC_RESULTS_20261118.md`；持久 `runs/motion_correspondence_20261104/continuity_online_a40_eval_20261118`，summary SHA `5236c8db9c820726d31c5411c4485c51dbd41659fe0d2b89b34b65c63c227cbd`，终态 SHA `f087bee9b2e704d33c76a4eaf8924694adcf519dffbb0e0308d1018a3dfe955e`，保留分组、训练曲线、失败例及机制。7 项回归通过，未重训或重选阈值。DO_NOT_RELAUNCH: YES。

用户授权推进在线 B/C 的冻结独立评价。podID1 A40 容器 root、CUDA0、/tmp overlay，在已验收训练源码快照上仅替换评估脚本，唯一 controller PID/PGID 422104，`/tmp/el_motion_continuity_eval_a40_20261118/{run.sh,eval.log,last_phase,output}`，持久 `runs/motion_correspondence_20261104/continuity_online_a40_eval_20261118`。逐文件核验并迁入冻结测试，val/test 共 2892 NPZ SHA 通过、训练候选池与 val/test 种子无交集，val 120/test 360 母场景。冻结验证集 FAR≤0.001 阈值后再评分，共 4344 窗，按预定 192 秒分摊合并母场景，强边界/交叉/突变单列。两臂逐批输入哈希，输出保留弱帧定位用于共同命中配对分析。验证、B评分、C评分、固定12例机制、CPU配对汇总依次进行，各阶段成功才进入下一阶段，成功阶段不重做；DO_NOT_RELAUNCH: YES，未启动训练。

2026-11-18 21:05:57（北京时间）A40 在线匹配 B/C 均已完成，唯一 controller 292621 终态 both_complete，训练进程均退出。两臂各 54 轮、每轮 5400 窗，末轮 epoch53/14580 步。C 18:24:49 接续；实际 B/C 全局 seed42、启动首批哈希一致、54 轮逐轮样本顺序记录及数据清单哈希完全一致。54 轮均验收，实际场景、噪声种子各 38,880，无跨轮重复。B 预生成 epoch03–53 共 51 轮（生成中位 118.40 秒、范围 112.76～123.66 秒），54 轮就绪等待中位 7.86 ms、最大 17.66 ms；C 全部复用，未生成重复轮。末轮已独立 SHA256 和 CPU torch.load 校验，B `3a2a29e7e93fd86f98f08333f109c3b5d2777db2970fc9419ffc531505c713e4`、C `da43df8d7bcdb117bbc5c05b0d8b01be1a5dc20827614f8214c1711eb84e25e2`；均含 optimizer、scheduler、AMP 和四类 RNG。持久 `runs/motion_correspondence_20261104/continuity_online_a40_formal_retry_20261118`，本轮只核验，未启动训练或后续独立评价。DO_NOT_RELAUNCH: YES。

A40 正式 B 已运行，当前 controller PID/PGID 292621、B PID 292688；持久目录 `runs/motion_correspondence_20261104/continuity_online_a40_formal_retry_20261118`。已完成首轮 270 步、5400 窗，首轮 `B/checkpoints/epoch00.ckpt` 137502057 字节经独立 SHA256 与 CPU torch.load 核对，SHA `b84a0485d8fd14f57d7b01a9434ad2f856a8dad26afbf8da54ec87f2895555f9`，optimizer、scheduler、MixedPrecision、四类 RNG 完整，独立记录 `B/first_archive_verified.json`。首轮实际顺序已持久化，C 尚未启动，继续由同一 controller 在 B 完成且校验后接续。已核验 epoch00/01/02 场景种子、噪声种子均各 2160 个且互不重叠；`three_epoch_seed_audit.json`。DO_NOT_RELAUNCH: YES。并行短测、来源、首发遗留恢复路径的修复及当前启动说明见 `CONTINUITY_ONLINE_A40_MATCH_START.md`。

正式第一次 controller PID 292256、B PID 292323 在读取旧 A100 完整恢复字段时退出，未优化、C 未启动。已定位 `prepare` 从旧 resolved config 继承 `resume_checkpoint=/tmp/el_1hz_resume_a100_20261117/B/resume.ckpt`；本次科学协议需要从共同初始权重开始。已修正新配置清空所有恢复字段并在训练前断言，保留首发原目录和日志。准许同一已验收数据与初值、原训练预算、同卡重新启动失败前尚未执行的训练；不重复并行短测或生成。

并行短测通过（PID 289520 终态）。B/C 的第1轮各 20 个计时步全覆盖 epoch02 CPU 生成，吞吐 40.81/36.07 窗/s，为各自单独预热的 99.54%/99.94%；数据等待中位 0.187/0.178 ms、P95 0.494/0.415 ms。epoch02 720 母场景、5400 窗、119.67 秒，继续使用同一数据计划与已核验冻结 val。准备唯一正式命令从 `/tmp/el_motion_a40_formal_controller_20261118/source` 运行 `/opt/conda/bin/python -m scripts.motion_online_a40_match pair <protocol> <protocol>/parallel_status.json <本地logs>`；445 项本地源码 SHA，源 manifest SHA256 `1976e6e72dee60a33acd695ade6572a54f3fbbdc3c34a1233b861e3f5c3cdaec`。A40 UUID GPU-b7a480e8-6033-7cdf-a551-9119ad539575，root，batch20×270步×54轮/臂，全局seed42，B→C单卡顺序，C逐轮与B作 data-order 对照。下一轮预生成，首轮、此后每3轮及末轮校验归档完整 checkpoint。完成须两臂终态及一致顺序，失败保留现场，DO_NOT_RELAUNCH: YES。

用户授权在 podID1 A40 做并行供数短测，通过后顺序启动 B/C 正式训练。已从 podID4 只读流式迁入冻结验证及已验收 epoch00；A40 root 在本地 overlay 校验验证 120 母场景、720 NPZ、442851552 字节逐文件 SHA，冻结三个清单哈希保持一致。新验证路径 `/tmp/el_motion_a40_frozen_val_20261118`。epoch00 从验收档逐文件核验复用 720 母场景并发布到 A40 `/tmp/el_motion_online_a40_optimized`，不重生成。正式 B/C 准备目录 `runs/motion_correspondence_20261104/continuity_online_a40_formal_20261118`，本地配置和训练根 `/tmp/el_motion_a40_matched_run_20261118`。短测以 epoch01 的 B/C 训练步同步生成 epoch02，以预先固定的吞吐比例、等待和并发覆盖率为门槛。唯一短测输出 `/tmp/el_motion_a40_parallel_20261118`，状态 `parallel_status.json`；/tmp 本地，CUDA 0，容器 root，KMP_AFFINITY=disabled、加载 worker spawn。DO_NOT_RELAUNCH: YES。

在线生成优化和 podID1 A40 预热均完成。相同配方 CPU 对照 36 槽/134 NPZ SHA256 一致，6 worker 生成吞吐 1.285×。第 1 轮 720 母场景/5400 窗全验收，第 0/1 轮实际 scene seed 和 noise seed 均无交集，冻结验证和测试哈希一致。A40 上用 `KMP_AFFINITY=disabled` 和 `spawn`，batch20、8 worker、FP16，各设置 28 步，后 20 步计时；锁页后 B 35.15→41.00、C 31.29→36.10 窗/s，CPU/CUDA 初始 RNG 哈希、首批内容和 28 步样本序列完全相同，全局种子均 42。正式训练入口支持 `--loader-start-method spawn`；现有 A40 配置为预热用途，实际冻结验证文件尚未迁至 A40。正式训练及跨轮并发未执行。稳定归档 `runs/motion_correspondence_20261104/continuity_online_a40_profile_20261118`，说明 `CONTINUITY_ONLINE_A40_PROFILE.md`；DO_NOT_RELAUNCH: YES（本次预热及已完成的第 1 轮）。

用户授权优化生成和 podID1 A40 预热，正式训练仍未启动。优化后第 1 轮在 podID1 容器 root、CUDA 隐藏、本地 overlay `/tmp/el_motion_online_a40_optimized` 按原保留种子生成，PID/PGID 283417，日志 `/tmp/el_motion_online_a40_optimized_launch/epoch01.log`。12 worker 初始被 OpenMP 限在 CPU0/64（同一物理核的两个逻辑线程），第373个母场景后仅将本作业 12 个子进程分配到不同物理核，保留在途计算，证据 `affinity_fix.json`。新进程实测 `KMP_AFFINITY=disabled OMP_PROC_BIND=FALSE` 让六个测试 worker 在 torch CPU 操作后保持128个可用逻辑 CPU。A40 UUID GPU-b7a480e8-6033-7cdf-a551-9119ad539575，启动预热前复核占用；唯一预热配置目录 `runs/motion_correspondence_20261104/continuity_online_a40_warm_20261118`，仅短步初始化和计时，不作为正式模型归档。DO_NOT_RELAUNCH: YES。

按母场景在线第 0 轮验收完成。恢复 producer PID 526206 发布 720 母场景/2700 条件/5400 窗，31 母场景复用，耗时 140.07 秒。三背景局部 1 Hz SNR 最大误差 1.38e−5 dB，实际重叠差为 0；两臂实际 DataLoader 各完整读 270 个 batch、2700 对重叠窗，样本顺序及输入/标签/mask 整体 SHA 逐位匹配。读缓存并审计的吞吐约 B 306.8/C 324.5 窗每秒，与每轮生成期分开统计。54 轮候选池已保留并核验隔离，本次只渲染第 0 轮。稳定验收归档 `runs/motion_correspondence_20261104/continuity_online_epoch00_20261118`，验收 SHA256 `35122d40e0ad75d3775e9e2ffb4cdb9c575423965f180a3c21dcf600014f82fc`。新匹配配置 `continuity_online_matched_20261118`，复现见 `CONTINUITY_ONLINE_EPOCH00.md`。缓存位于 `/tmp/el_motion_continuity_online_v2`，历史与冻结评估保留。未启动正式训练、GPU 预热或下一轮生成。

用户授权实现按 epoch 在线生成并验收首个完整轮次，暂不正式训练。唯一执行在 podID4 root、CUDA 隐藏、/tmp overlay，数据根 `/tmp/el_motion_continuity_online_v1`，控制日志 `/tmp/el_motion_continuity_online_v1_launch/epoch00.log`。脚本 `scripts/motion_continuity_online.py init <root> <冻结正式数据审计目录>` 后执行 `produce <root> 0 --workers 12`，计划保留 54 轮不相交的候选母场景种子，但本次只生成 epoch 0。每轮 12 格 × 60 母场景，白/有色/非平稳 30/15/15 每格，三种有线条件各两窗，另 540 个同母 H0 两窗。完整源、标签、局部 SNR、干净谱、同母背景、波形及重叠检查过关才原子发布。其后用实际训练 DataLoader 脱离模型完整读取 B/C，比较顺序、内容摘要、吞吐与读缓存重叠；冻结验证和测试照原清单。DO_NOT_RELAUNCH: YES。

首个执行 PID/PGID 525108 退出于 case 31，频率元数据 float32 恰在整数边界造成一个线分量按 floor 重建标签偏一格；局部 SNR、背景与目标波形一致。已把该情形标记为候选拒绝，完整通过的其他候选仍须通过相同标签要求。恢复执行 PID/PGID 526206，`/tmp/el_motion_continuity_online_v2`，同一请求和种子，逐文件校验后复用失败现场已记录的 31 个母场景，其余未形成完整审计的产物留在原路径。两次日志与验收证据均保留。DO_NOT_RELAUNCH: YES。

连续弱线训练数据复核：已确认当前 B/C 实际从 `continuity_master_root` 读取固定 900 个母场景，epoch 0/1/53 抽查同索引输入、标签逐位一致；旧 v4 在线版按 epoch 换母场景种子。当前固定训练白噪单一、实际 H0 为 0、弱段起点 147～211 秒。暂以旧配置作可追溯对照，下一步先完成训练数据扩充和验收，不启动旧 B/C 配置。

CPU 数据丰富化试样完成：24 个新母场景、白噪/有色/非平稳 × 孤立/近邻/远邻/H0 共 288 变体，63 次候选尝试。重叠差 0、标签及同条件干净分量逐位匹配、局部 1 Hz SNR 最大误差 7.45e−6 dB、弱段起点扩至 18～307 秒。podID4 root 临时目录 `/tmp/el_motion_continuity_mixture_pilot_v1`，结果及源码校验发布至 `runs/motion_correspondence_20261104/continuity_mixture_pilot_20261118`，audit SHA256 `3dcd76ecfb718e574178215432db4ba1ccd4bd505a01e5280da21b6e22985b3b`。旧白噪样本抽查精确重放，回归 7 项通过。下一步候选为 6 个 720 母场景训练批轮换，保持每轮 5400 窗、含 1080 H0，完成全量数据验收与拟合健康检查后再做正式对照。设计、证据及边界见 `CONTINUITY_TRAIN_DATA_REVIEW.md`。全部正式验证、测试及旧 B/C 归档保留。

2026-11-18 连续弱线任务在 `codex/line-motion-correspondence` 原工作树继续，基线 `9c0486c`。旧 12 对审计完成，首轮连续试样物理核验 24/24、核心资格 8/24（失败）；第二轮固定限次候选和局部 1 Hz 标定后核心 24/24、56 次候选尝试且每格 2/2。源状态、局部噪声、原始长波形切窗与逐帧标签核验通过。不将试样算作独立集。对应计划及报告为 `DATA_FIRST_CONTINUITY_PLAN.md` 和 `DATA_FIRST_CONTINUITY_AUDIT.md`。

正式数据 CPU PID/PGID 507467 已结束，终态 data_accepted，用时 469.7 秒。900/120/360 母场景与 12 格每格 75/10/30 全部通过，5592 个条件文件逐个 SHA256 核实。请求哈希 `17546b61e70d45d571dcd1b153cf291aa16ae20f553a5d38290bbaf09a87c883`，实现哈希 `9749d9282b0a85f8cfe3ce7ef1708d4cf7ea5f8d7ac28c8eb7c3b5139276ec61`。pid 日志 `/tmp/el_motion_continuity_formal_launch/run.log`，正式数据非 GPFS 本地 `/tmp/el_motion_continuity_formal`，审计、失败试样、图像、包络及冻结源码在持久 `runs/motion_correspondence_20261104/continuity_data_audit_20261118`。DO_NOT_RELAUNCH: YES。

阶段三 B/C 已准备 resolved config、原初值派生和相同 5400窗/轮 × 54轮规则，持久 `runs/motion_correspondence_20261104/continuity_matched_20261118/{B,C}`，本地 `/tmp/el_motion_continuity_training`。B 参数 11424601，C 11430649。当前四张 A100 和 hx4 的八张 A40 均有其他作业。node06 的单张共享 A40 检查时 0 MiB 且无 compute 进程，podID1 容器 root、有 GPFS 直挂、本地 overlay、现有依赖覆盖下 Torch 2.0.1/Torchaudio 2.0.2/Lightning 2.0.9 可导入。跨 namespace 预留查询被 RBAC 拒绝。已询问是否授权使用这张共享卡。训练、GPU 预热、验证冻结阈值、独立模型评价均尚未启动。

2026-11-18 最新终态：三臂 54 轮完成且完整数据顺序摘要一致，末轮 checkpoint 已校验归档。360 母场景源状态审计后固定验证阈值，三臂独立推理各 450/450 批及母场景配对汇总完成；controller 状态 complete，`summary.json` SHA `f1efb4ec107137d01a4e57a62bae5ccbf4be099d2077a62270f641ce57528a44`。C−B 弱召回 +0.477 个百分点（95%CI +0.035～+0.942）；监督−C −1.927（−3.290～−0.564），停发误填 −2.665（−4.384～−0.981）。仅白噪仿真，分组区间、各项分母与局限见 `CALIBRATED_INDEPENDENT_RESULTS_20261118.md`；训练/验证曲线已拼接并校验发布至 `weak1hz_eval_20261118/curves`。不重复训练或评价；新增背景条件须另行设计。

推理后补充标签审计已完成：只读取 C 缓存的离线输入/标签和源状态，不读 logits、不做模型前向；360 对 B/C 各 23040 个弱像素均为有效正标签、D 停发无同频其他线碰撞、H0 全负，配对 SNR 与背景功率一致。源快照 `/tmp/el_1hz_label_audit_20261118/source`，脚本 SHA `201239b7a542735b074f1a53de00ca851caa428f68116debbf88fa0ff76746a7`，CPU PID/PGID 497713，`label_audit.json` SHA `6b45be7ef8e5849d095a1da9e500baabff50d6ec45333f5bb2b4a07398963a3d`。DO_NOT_RELAUNCH: YES。

校准/评价controller GPU1 PID/PGID 496527 已完成，日志 `/tmp/el_1hz_eval_20261118/{controller,validate,independent,summary}.log`。验证集阈值 B 0.6960、C 0.6993、监督0.6972，各38288087有效负像素，10000-bin FAR≤0.001规则，`thresholds.json` SHA `21d1ec313a4a280017194ed6a3ad3dd539c275eb4582c8f29abc701807b5120e`；独立推理和配对汇总均完成。

以下为按发生时间倒序保留的历史记录；其中进行中或尚未启动的描述以本页最新终态为准。

验证前A100 GPU1 root预热通过：batch4、4 workers、8个测量批约44.24样本/秒、平均数据等待0.0585 s、峰值475447296字节、logits有限，三臂验证前5个输入/标签/mask逐位一致；既有缓存测试1项和配对指标测试2项通过。已准备唯一controller `/tmp/el_1hz_eval_20261118/controller.py` SHA `ae9d2a835ef8d4ea8849fc881bf3c80a408b816c5105214d394028d7fbc32a97`：依次运行验证集10000-bin FAR≤0.001阈值、独立360对三臂、CPU母场景配对汇总；严格前一阶段终态成功才进入下一阶段，每阶段创建独占launch标记，失败保留现场不自动重跑。使用GPU1、root，启动前复核空闲；执行过程 `controller_status.json`，终态 `summary.json`。DO_NOT_RELAUNCH: YES；尚无阈值或独立检测结果。

独立源状态CPU审计 PID/PGID 495388 已完成：360/360对、1800变体通过，弱段/真实停发各32帧，逐对核验C变体弱段实际1 Hz SNR与冻结值相差<0.001 dB，范围−2.989至+5.993 dB，背景均白噪；B/C共享目标轨迹及背景功率，但本次该SNR逐帧重建专门对C执行。运动组稳定126/小漂移84/较明显运动150。`source_audit.json` SHA256 `76cbbcd040af3f93b51816661ec729400cd9c9813609e4df8006f108eac1772d`。未读取测试预测。GPU0及GPU3已有他人进程，GPU1/2空闲，后续优先GPU1、root；运行前检查内存/进程并预热。

2026-11-18 三臂续训完成并核验：C/B/监督均epoch53/step14580，三个持久末checkpoint SHA256依次 `877c9119ea6c6f92f3072c75b86789e56baf3c203a3f9bbc7804980a6e2b5372` / `1ca6a92fad174c1ca0498a7b036ed2c531e0de6e97d002114360ba0edbeeae74` / `06b2a7e6c2c2f33fcf6f0bf152fb58e11e03ab58fbb9c73f7eedd4f50519f377`，与归档日志一致且含完整训练状态。拼接原运行和续训记录后，每臂54轮、每轮5400样本，三臂所有轮次顺序摘要一致；摘要覆盖sample_id、名义SNR、场景和噪声seed，不代表逐样本输入逐位核验。原白噪360母场景冻结清单 `4e04f2335bebff0aef68ed525fbab3f545cae6db214c00e4dc7af36154bd8`；先做CPU源状态/逐线1Hz SNR审计，再仅用验证集冻结各臂阈值，再独立评价与母场景配对区间。两对先验比较B→C、C→正对应，稳定/小漂移/较明显运动分组，白噪结论不外推有色；C前18轮A40后A100。唯一工作 `/tmp/el_1hz_eval_20261118`，持久 `runs/motion_correspondence_20261104/weak1hz_eval_20261118`，root，逐批缓存本地，源清单SHA `3d831f4281c05e2bcedb1cc2068d239422f76caad4bf02d4dcd025a7e43f38fe`；脚本 `scripts/motion_calibrated_evaluate.py` SHA `5f13b5078284ce29df84f8909fec25d19fe49b2b343e72610aef9b7b44f45a3f`，两场景CPU预检通过。审计、验证、独立推理、汇总各仅运行一次，失败保留现场不自动重启；依赖阶段仅在前一阶段成功后启动，DO_NOT_RELAUNCH: YES。当前尚未启动完整审计或评价。

三臂root续训已启动：C GPU1 PID/PGID 442647，B GPU2 PID/PGID 442652，监督 GPU3 PID/PGID 442636。唯一日志 `/tmp/el_1hz_resume_a100_20261117/{C,B,supervised}/training.log`。三臂 `resume_verified.json` 分别确认epoch18/step4860、epoch48/12960、epoch45/12150，优化器/调度器/AMP状态比对通过，保存的RNG已恢复（未使用legacy豁免）；续训后32步loss/梯度有限且参数更新，峰值分配19596475392/18665664512/19596521472字节。一次资源采样GPU1/2/3为90%/87%/85%；不代表全程平均。C跨A40→A100不保证逐位等价；三臂首个新周期归档及完成仍待核验。任何失败保留现场、不重复启动。

清理后为避免从头重复训练，已在podID4以root准备三臂独立checkpoint续训：C从完整epoch17/step4860转至A100 GPU1，B从epoch47/12960用GPU2，监督从epoch44/12150用GPU3；均延续原校准数据、batch20、8 workers、54轮/14580步、优化器/调度/AMP/RNG，C此前前18轮在A40，后续比较须注明跨硬件。当前三卡均0 MiB且无compute，GPU0他人占用不干扰。源快照 `/tmp/el_1hz_resume_a100_20261117/source`，源manifest SHA256 `6b77eae65390258c01222f344183659c446c0588c461c16e8294ed521d209edb`，持久 `runs/motion_correspondence_20261104/weak1hz_resume_a100_20261117`；配置SHA256 C `7635b7746d50c24271de842e71c472b14f6fa01e06382393e5401a5e055eb3a8`、B `39dd553b48acf01ddac8ef4c35ade42237c1e67bcc24d6ca21ceab53beecd394`、监督 `29f7d1ba7a0b3dc179d022c3df303d8498541a9d194af81ea17b5e6287081751`。已验证母checkpoint哈希、完整状态；既有真实Lightning续训边界测试2项和首个归档不重写前一轮测试1项通过。每臂使用 `scripts/motion_calibrated_continue.py run <scratch> <durable> <arm>`，首次epoch跳过已归档前驱，再每3轮本地→暂存→SHA发布，期望epoch53/step14580及各自status；存在对应旧B顺序记录的轮次必须逐轮一致。首次启动须记录PID/PGID并核验完整恢复、有限loss和进程，DO_NOT_RELAUNCH: YES。

2026-11-17 用户要求重训前清理旧信噪比实验中间文件；已确认无相关活动进程，按预先固定的精确文件清单以podID4容器root执行，计划及逐文件删除记录/结果在 `runs/motion_correspondence_20261104/cleanup_old_snr_20261117/{plan.json,deletion_log.jsonl,complete.json}`。共删除3916个文件、35976620534字节：GPFS旧双臂逐批预测1500个13064776876字节，旧A/B非最终周期checkpoint 16个2176478672字节；node09本地旧预测2250个19587481026字节、旧渲染150个1147883960字节。清理前后校验旧A/B最终epoch26、旧C/监督末模型、阈值和主要汇总SHA256不变；新口径三臂恢复checkpoint、独立清单、本地容灾副本、旧结果图表及原失败现场保留。删除原始逐批缓存意味着后续若要重新分析原始预测须重算，不能将重算当盲测。共享runs占用由约22GiB降至7.1GiB；`df`仅显示文件系统总空间，未查得用户/文件集配额，不能保证长任务配额充足。三臂仍是失败终态、停在C epoch17/B epoch47/监督 epoch44，未续训；是否续训必须使用对应完整checkpoint和优化器/调度器/AMP/RNG，保留原随机序列及54轮预算，不得从头重复启动。

2026-11-17 用户要求今后所有实验以容器内Linux root执行，已更新本工作树 `AGENTS.md` 的Docker/Kubernetes示例及身份规则；GPU占用、配额、历史任务不得重启等约束仍有效。针对先前三臂 `Errno 122`，新做同目录1 MiB完整写/fsync/读回：pod GPFS直挂普通UID和root均成功，hx4 NFS普通UID和容器root均成功；同一root创建的文件，hx4 NFS视图显示UID65534/GID4294967294，而pod GPFS直挂视图显示UID0/GID0；不能单凭这一显示差异判断服务端凭据映射。另用真实约132MiB checkpoint先目标暂存、fsync、源/目标SHA256一致后发布：监督epoch44以UID20240803直挂发布SHA `82a9ee5dc8f84796c623760230c4d8206db7e0945951e17a209692b54fc088a8`，B epoch47以pod root发布SHA `04e179d5298b869af602ce002651c6b0cfaf0a1382df2d7c27220a31b402970a`，C epoch17以hx4 root通过NFS发布SHA `5157ef59b2f5becf7f0179cd20bbdeb3f0bbbe0ad457f02c3e00b3579df7d225`。三者原本地副本及失败 `.tmp` 仍保留；有限测试表明此时两种身份均可写，不证明历史故障因非root或配额今后不会再满，必须核验实际额度。三臂仍未完成54轮、未恢复训练、未定阈/评价；初期共同18轮及B/监督共同45轮顺序摘要一致。宿主机本地恢复档 `/data/home/huangxian/exp_lite_snr_recovery_20261117` 保留。

A100两臂正式训练已启动：B GPU2 PID/PGID 419194，正对应监督 GPU3 PID/PGID 419198，日志分别为 `/tmp/el_1hz_matched_a100_20261117/{B,supervised}/training.log`；两臂前32步有限loss/梯度、已更新，峰值显存分别18674055680/19598031872字节。C/B/监督首个batch输入、标签及mask联合hash均 `6cd207b5b005342d24862ac5c37fa74f90dbc23606c3826d769e3688a0e667f1`，各自epoch0的5400样本顺序摘要均 `15f9f030a9484201b22aaec52c25c1e2b1e2dcef59e5487790f1f11b1910defe`；其余轮次待核。C到epoch index2，A100两臂到epoch index1，首个归档均待核验。以各自 `launch.json`、进程和终态判断，不重复启动。

新口径白噪独立test清单在评价前冻结 `runs/motion_correspondence_20261104/weak1hz_matched_a100_20261117/independent_manifest.json`，SHA256 `4e04f2335bebff0aef68ed525fbab3f545cae6aa6db214c00e4dc7af36154bd8`：test base seed 20261118，连续360母场景、每对A/B/C/D/H0，不按模型或外观筛选；与54轮训练、120验证、旧1440开发候选及旧360独立场景的已枚举scene/noise seed均无交集。尚未渲染、做源状态审计或评价，不能宣称通过；仅白噪，需单独规划有色/非平稳分布外回归。后续先验证集冻结阈值并核验每轮数据顺序，再统一评估；原有测试此前已使用，不称新盲测。

2026-11-17 用户要求回顾旧实验并在A100继续可比较重训。旧独立合成集B/C弱召回差区间跨零，正对应监督相对C也无稳定弱召回净收益；固定概率直乘门控已损害弱线，不重启该候选。当前新SNR下C仍在hx4运行，不重复训练；补两条单GPU对照：B固定同频和C+正对应监督（显式仿真轨迹额外监督、权重0.002），均54轮×5400、batch20、8 workers、同种子、校准规则和checkpoint末轮；B的相关卷积取C初始化的零偏移通道，监督臂初值与C逐tensor一致。C在A40、两条新臂在A100，不宣称同硬件数值严格一致。已有C训练源清单427项与当前逐项一致；跨机器对epoch0/26各A/B/C/D/H0共10个样本的输入、标签及有效mask哈希一致，仍须训练后逐轮顺序核验。podID4 GPU2/3其他进程退出后各0 MiB，预热batch20：B约51.19样本/s、峰值18569803264字节；监督约50.86样本/s、峰值19499042304字节；有限loss/梯度。仅为短预热。node09 `/tmp` overlay在非GPFS本地ext4；唯一源快照 `/tmp/el_1hz_matched_a100_20261117/source`，B和监督本地子目录与持久 `runs/motion_correspondence_20261104/weak1hz_matched_a100_20261117/{B,supervised}`；分别配置SHA256 `cb48026151608092284cd79b84ba62cc4a4ab0205ea1367192dc4b1881fe9df2` / `941261230693dbe0d4f902f14fcc29cce4476e94aab760873c3586809f603016`，源清单SHA256 `17bc4db660ab929211c20224b065fe9bc1a3d27d63b5f0df60f092083371712e`。每臂仅启动一次 `scripts/motion_calibrated_matched.py train <scratch> <durable> <B|supervised>`，GPU2/3，状态/终态及每3轮SHA校验持久归档，目标epoch53/step14580；DO_NOT_RELAUNCH: YES。A不在本次加训，旧阈值不用于新模型重新标定。

正式重训已启动 hx4 PID/PGID 909175，GPU0，日志 `/tmp/el_1hz_retrain_a40_20261117/training.log`；启动核验 `startup.json` 至第8步：首批loss 0.11360、第8批0.06489，梯度有限、参数更新已观测、初始化hash一致、峰值显存19597466624字节。完成、失败或连接退出均不得据此重复启动，须核验进程及持久 `launch.json` / `status.json` / 检查点；首次归档在第3轮完成后，当前不声称训练或归档已完成。

2026-11-17 A40重训预热完成，batch 4/8/12/20 实测 23.78/9.15/32.06/34.17 样本/秒，8 workers、AMP，batch20 峰值分配19497686528字节、测量期平均数据等待0.0042秒，选择batch20；预热只各10步且含环境波动，GPU监视覆盖多次初始化平均约21%、最高98%，不是正式训练持续利用率。GPU0 UUID `GPU-7f92f70c-351e-3d70-c06f-c3981521b5ba` 再查0 MiB无compute。准备唯一正式任务：hx4 UID/GID 20240803，`CUDA_VISIBLE_DEVICES=0 /workplace/conda/bin/python /tmp/el_1hz_retrain_a40_20261117/source/scripts/motion_calibrated_train.py train /tmp/el_1hz_retrain_a40_20261117 /data/gpfs/huangxian/cds/exp_lite_motion_correspondence/runs/motion_correspondence_20261104/weak1hz_retrain_a40_20261117`，54轮×5400样本、batch20、每轮270步，配置SHA256 `f68035c49327fa418ca5a95b1e8e1a216fc41c03859dc4650e84c9e412e8f16e`，source manifest SHA256 `e57c9e2a448c1b2e1881ee120ff608626089ac3ebee3c6d3b3198543bc97ac87`；目标 `checkpoints/epoch53.ckpt`、`status.json`，每3轮目标侧暂存并哈希确认归档，高频输出/日志本地，存档失败不自动重跑。DO_NOT_RELAUNCH: YES；启动后须记录实际PID/PGID并核验有限loss、梯度、GPU及终态。

2026-11-17 用户要求按1 Hz对齐版重新训练并同意全部A100忙时使用空闲A40、提高吞吐、增加轮数。新规则：弱段目标线功率 / 同弱段实测白噪全带功率×1000，按母场景均匀采样 −3 至 +6 dB；弱段32秒、衰减6 dB、背景突增0，−6仅作压力点。保留原模型C结构、随机初始状态、其他轨迹多样性；计划54轮，每轮5400样本，较原27轮增加一倍，批量在短预热后按吞吐确定，批量/优化步数变化使训练预算不能宣称严格匹配旧模型。A/B/C/D/H0共享同源白噪，控制的是**弱段聚合SNR**而非每个单帧；不把旧测试当盲测。生成器为可选参数，原协议默认路径保留；65个训练/验证样本预检、2项测试通过，B/C实际SNR偏差<0.001 dB，54轮训练母场景种子与120验证种子无交集。podID4四卡已有其他进程；A40 hx4 GPU0检查空闲后执行批量预热，本地 `/tmp/el_1hz_retrain_a40_20261117` 所在 `/data/docker` 为ext4，持久输出 `runs/motion_correspondence_20261104/weak1hz_retrain_a40_20261117`；podID4早期已准备但未训练的草稿保留。预热尚在运行，未启动正式训练；训练前须复核GPU0与预热产物并记录唯一PID、配置、终态及 DO_NOT_RELAUNCH。

文献SNR展示仿真CPU任务 PID/PGID 409991 已完成，五档实际弱段1 Hz值均与请求相差小于0.001 dB；本地输出经目标侧逐文件SHA256校验并发布至 `runs/motion_correspondence_20261104/literature_snr_examples_20261117/figures/`，本地副本保留。独立核查弱段32帧均为活动正例、D真实停发32帧无正标签、H0零正像素、C邻线间隔4 Hz且比弱线强18 dB；首次核查因把来源角色误写为 neighbor 而 StopIteration，改用生成器实际 `background_neighbor` 后通过，未重跑展示任务。三篇文献公式、名义与逐线SNR差别、窗和取样假设及结果详见 `LITERATURE_SNR_ALIGNMENT_20261117.md`。未训练、运行模型、改数据分布或重选阈值。

2026-11-17 用户要求研读 `/gpfs/home/huangxian/cds/exp_lite/docs` 三篇并对齐SNR、生成有依据的典型仿真。原3个PDF均为该仓库未跟踪用户文件，不移动或提交。已按页提取原文：Xiao 2025 Eq26/28是单线时域功率及 `+10log10(256)` 的理想带内换算、带内0至6dB为主要比较并有−2dB；Xiao 2026 Eq7/10是1–3条线的合成前景总功率/噪声，训练−18至−24dB、fs512、Hann 1s；Chen 2026 Eq20为A²/(2σ²)，Eq23给出FFT增益（文中A对多线场景的确切赋值不充分说明）。同口径条件换算及窗、单线/总线、时间状态限制须详列，不把条件换算当原文逐线标注。典型样本固定用现有二维 `generate_spec_v4_mainline` 的单线注入/同种子白噪，目标弱段32s、弱化6dB、背景突增0，缓慢小幅运动，按实际弱目标功率/1Hz白噪计算指定 −6/−3/0/+3/+6dB；−6为额外压力，其余为与文献量级条件相符的演示，不称自然分布；额外0dB同母A/B/C/D，其中邻线相对弱线18dB明确为压力。保留现有训练模拟器、数据、模型和阈值，不重训或以测试成绩调整。CPU脚本 `scripts/render_literature_snr_examples.py` SHA256 `68f6dcb3f222ed1d7a2af651abf7c1e20a3a937232526e6d4b6c1542894f04c7`，临时输出 `/tmp/el_literature_snr_20261117`，唯一持久目标 `runs/motion_correspondence_20261104/literature_snr_examples_20261117`，高频本地，校验后回传；DO_NOT_RELAUNCH: YES。3d_query引用的功率比函数只读，不使用其三维模型。

1Hz训练弱线核查完成：CPU PID407330退出码0，40个B/C样本、30母场景同种子噪声波形与H0逐弱帧FFT核验通过；`results.json` SHA256 `5fcf30efd847b48f69317b4e798c1c49ed8069aeed4c9088e8ab56c116646c47`，样本53/55同母场景16帧目标平均118.70Hz，线／实际全带噪声−60.57dB，线／白噪1Hz参考−30.57dB，线／纯噪Hann周期图PSD×1Hz为−29.97dB；两个1Hz口径都不含邻线。B20白噪参考中位−27.84dB、C20 −27.13dB；B/C共10个共享母场景、不是随机样本，单帧谱估计方差高。Hann 1秒窗1Hz网格但ENBW约1.50075Hz，PSD归一后乘1Hz，不称未经修正的单FFT bin噪声。曲线 `example_snr.png` SHA256 `c055b813b4fb0a664170565404d037d397be498c4a7774e4ae18cb84ad368ad7`；细节、3d_query只读工具及图中绿色正标签/红色背景增强解释见 `TRAINING_LINE_SNR1HZ_20261117.md`。结果和图经本地暂存、目标侧校验后发布，保留原件。未训练或改阈值；3d_query CodeGraph两次损坏错误，未修复其索引或改动其代码。

1Hz SNR CPU核查已启动PID/PGID 407330，日志 `/tmp/el_snr1hz_20261117/run.log`；进程终态及 `results.json` 均完成、校验发布前不得重复启动。

2026-11-17 用户要求结合3d_query工具核查弱目标1Hz SNR，并解释原图颜色。已两次尝试3d_query CodeGraph，均返回 `database disk image is malformed`，未修复或改动索引，后只读检索找到 `src/query3d/simulation/snr.py::target_snr_db_from_power` 的单线功率／1Hz噪声功率口径及FBT分量工具；后者是三维beam域、不可不加区别直接搬到二维。本次固定先前epoch26训练索引0–99中B/C共40样本、30母场景，重建每样本同种子源状态和纯背景H0，检查时域背景功率与Hann FFT逐弱帧一致；用实际目标逐帧功率分别除以白噪全带功率/1000Hz和目标最近频点噪声Hann PSD×1Hz，弱帧先累加线性功率后取比，引用3d_query的比值函数；同场景背景6dB增强保持原状。Hann等效噪声带宽约1.50075Hz、谱线总功率/1Hz PSD不是未经修正的单FFT bin SNR；邻线及其他线不计入噪声，结果不是SINR。样本53预检噪声功率与同母H0精确一致、16个弱帧FFT误差最大0.00051且容差通过；白噪PSD与线性聚合单元测试1项通过。只做CPU、不训练、不用模型；脚本 `scripts/audit_training_line_snr1hz.py` SHA256 `6ef664ec0119b7a1e9ff47c88d393f3381a93a06e70ab4612a4be51aac387e46`，只读3d_query utility SHA256 `fcaa9203a3d8847b88021daec0c1242e2a51cecd3c83eec93f803f1e14fb598d`；临时 `/tmp/el_snr1hz_20261117`，唯一持久目标 `runs/motion_correspondence_20261104/training_snr1hz_20261117`，DO_NOT_RELAUNCH: YES。

用户要求改用 MATLAB 风格彩色图并认真审查可能的数据问题。已用 `jet` 和统一dB色标发布训练全图、事件放大及无噪118.75Hz单频网格控制图至 `runs/motion_correspondence_20261104/training_figures_matlab_20261117`，目标侧暂存、SHA256校验后发布，本地及早期草稿保留；横频纵时、图例是辅助源状态颜色而实际分割标签为二值。首100训练索引/70母场景核查结果 `audit100.json` SHA256 `301b49a9dce202008abf1bb221fe144d0be94d8a9ffec06c5a8b2389a515a20a`：正标签100/100可由代码源状态重构，100/100事件窗有6dB背景增强，20个H0事件窗相对窗外功率中位+6.03dB；80个有线样本目标均为最弱平均幅度线；180652活动线帧中90408距上方整数频点更近，而标签一律floor，受控118.75Hz单频FFT峰119、标签118。20个C中9个出现多源同像素。以上为确定的生成器设定与有界抽查，不能据此证明性能原因或实测自然分布；C/H0有配对相关，未改仿真器或模型。详细 `TRAINING_DATA_INSPECTION_20261117.md`，绘图/核查脚本SHA256分别 `75bc9c88190c34f6811fc09319e5816d0a507f82cad420048e369e4e070cb05f` / `1cb6573fd722d2a02e5e53863cc7d164dcce6f690ef6d672d53576ccd451c938`；无模型前向、训练或阈值重选。

2026-11-17 用户要求查看当前仿真训练图（频率横轴、时间纵轴）。使用既有C训练resolved config、真实在线训练dataset、末轮epoch index26的实际混合SNR课程；按训练索引升序只依真实源状态选择首个弱段≥8秒的同母场景，预检得到block5/pair35、索引50(A)/53(B)/55(C)/57(D)，H0取索引58独立母场景；白噪、目标弱/停发16秒，不根据模型结果或图像筛选。CPU生成全图及局部放大，真实正标签叠加，停发参考轨迹明确非正标签、边界单列；不前向、不重训。脚本 `scripts/plot_motion_training_examples.py` SHA256 `d03085d7060e691687a1166abd42e27907362995a28222c2fdbf9969fc01cf9a`，容器本地scratch `/tmp/el_training_fig_20261117`，输出先在本地生成、再校验发布到 `runs/motion_correspondence_20261104/training_figures_20261117`。此前第一个训练quartet弱段仅1秒，因此为可读性按上述规则取首个≥8秒，不宣称该图代表全部训练数据。

白→有色配对反事实完成：CPU汇总PID401689退出码0，`summary.json` SHA256 `a20bce32e0be55cb5b2398dc5a2eb308e6b6da64c15f3431c6846f8c930b9a0e`。120对等权、有色减白：H0负像素FAR +3.0391个百分点（95%CI +3.0105至+3.0681），白44/7864320、有色239046/7864320；H0场景告警3/120→120/120；B/C弱召回21.03%→10.31%，差−10.72个百分点（CI −17.32至−3.88）。分别满足前定误警与弱召回条件；有色误报238089/239046落在bin0–63。真实停发误填3.13%→6.51%，差区间跨0。整段功率差中位+0.00013 dB，弱帧差仍有约±1.1 dB范围；该实验检验含局部频谱功率变化的模拟有色处理，不能把机制定位到某层或完全排除局部功率影响。详见 `PAIRED_BACKGROUND_COUNTERFACTUAL_20261117.md`；只用参与标阈的原验证母场景，不是新独立测试。无训练或阈值重选，白缓存和本地有色预测均保留。

CPU配对汇总 PID/PGID 401689 已启动，日志 `/tmp/el_paired_background_20261117/summary.log`；等待 `summary.json` 与进程退出后核对结果，禁止重复启动。

GPU0共享低并发推理完成：PID401304退出码0，600/600有色变体、150批预测本地保留，白验证首批logit重放最大误差0；PyTorch峰值分配474398720字节，推理循环43.16秒（含每批0.2秒让出），原GPU进程均仍存在。`inference.json` SHA256 `763e4189b61ccff9255b94f9c1e634ad3e3adcc5baf60f12ea568b9fd493045b`。下一步唯一CPU汇总原白预测及有色预测，计算以母场景为单位的配对置信区间，不重做推理。

用户授权共享下，GPU0单进程推理已启动 PID/PGID 401304，启动瞬时GPU0 72%/6383MiB、原compute进程保留，日志 `/tmp/el_paired_background_20261117/infer.log`，DO_NOT_RELAUNCH: YES；须核验验证首批重放、预测数量、PID及终态后才开始CPU汇总。

白→有色配对CPU准备完成，PID400860退出码0；600/600白输入、标签、mask与原缓存逐位一致，600有色样本与对应白样本的scene/噪声seed、轨迹、活动、事件、正负标签和valid一致。`prepare.json` SHA256 `eb124d175cf4a3bfac1b4d3afef3f36eb83ae208849581a134d33b94addd2b71`。按120个B变体计有色减白整段背景功率中位+0.00013 dB、范围−0.02479至+0.03349 dB；1309弱帧功率比中位−0.00681 dB，范围−1.1068至+1.0051 dB，需在报告中保留局部波动。依据用户明确授权在GPU0与已存在进程共享，最新GPU0约6383MiB、0%瞬时利用、GPU1约6405MiB/100%，各有其他进程；选择GPU0低并发、单卡、不终止既有进程。即将启动一次推理；标记/PID随即登记。

白→有色CPU准备已启动 PID/PGID 400860，日志 `/tmp/el_paired_background_20261117/prepare.log`；核验完整600样本和120对终态前，不启动GPU预测，也不重复启动准备。

2026-11-17 用户授权执行已定白→有色配对反事实，并明确允许使用正在共享的GPU0–1；不得终止或迁移其他任务。模型C末轮hash `bfe5ff9d15c9321d8dda3270b9f63809af124e14a8d2c7205f29b3300162d90f`，验证冻结阈值0.7812、600张/120验证母场景，原白预测150批复用。首批白输入/标签/mask与缓存逐位一致，有色输出标签及source事件一致；单元测试及现有配对bootstrap测试共3项通过。将用 `scripts/motion_background_counterfactual.py` SHA256 `13438beec4080d6459ede74e795d5d504230565052a87a5fafedc848686056c3` 分阶段执行：CPU两worker生成及逐样本核验→用户指定单GPU低并发预测→CPU母场景配对bootstrap。每帧实际背景功率差由同源信号时white_snr−colored_snr算出，整段实际功率由模拟器记录；区分名义及实现功率。唯一持久目录 `runs/motion_correspondence_20261104/paired_background_counterfactual_20261117`，本地overlay `/tmp/el_paired_background_20261117`；期望依次 `prepare.json`、`inference.json`、`summary.json`，每阶段只启动一次、失败保留、不重训、不重标阈；DO_NOT_RELAUNCH: YES。前次GPU0/1均被其他计算占用，用户已允许共享，推理仅一张卡、batch4且batch间让出0.2秒，保留所有现有进程；启动前重新检查利用率、显存及身份。首批CPU预检产物 `/tmp/el_background_preflight_20261117` 保留。

缓存诊断已完成：PID385715退出码0，`summary.json` SHA256 `a1e81c980feba366e3dca07183e9ef15f912ec3b06971493b7676810b390ab96`。C的7146个弱帧命中826、目标±2 Hz内无越阈像素6243、邻域越阈但区间峰越界22、候选被其他线占用55；均为帧加权描述，逐母场景召回与原结果完全一致。有色和非平稳H0的误报分别99.63%/99.56%位于0–63 bin；其场景频率平均输入与误报率等级相关中位0.695/0.692，仅为相关。结果结合A/B/C及监督约束、背景生成公式、白噪验证缓存及非配对混杂，见 `CACHE_DIAGNOSIS_20261117.md`。唯一后续提案是冻结C在120个既有白噪验证母场景做白→现有有色的配对反事实，预先定H0 FAR和弱召回双判据，记录实际总/局部功率差；提案未执行，不重训、不重选阈值、不把该开发分析当独立测试。

CPU缓存分析首次启动 PID/PGID 385715，podID4，日志 `/tmp/el_cache_diagnosis_20261117/run.log`；未调用GPU或模型，终态前不得重复启动。

缓存分析启动前发现pod的旧版SciPy相关结果无 `.statistic` 属性；已改用兼容的 `[0]`，新脚本SHA256 `4cd12313292570b50872f778a31966d85d0222e900415061d5e22ec702fbe21e`。预备目录已建，但前向/离线分析均未启动，尚无PID或结果；在此已建目录中继续预检及首次启动。

2026-11-17 用户要求复用缓存定位弱召回和有色/非平稳误警，提出最小可证伪后续，不重训、不重选阈值。拟对C既有450批独立缓存做CPU离线分析，冻结0.7812：B/C活动弱帧按既有一对一2 Hz匹配分命中、匹配竞争、邻域越阈值但连续候选峰越界、邻域无越阈像素，逐母场景重算召回并断言与原汇总一致；H0按背景和固定0–31/32–63/64–127/128–255 bin分别计FP与有效负像素，计算逐场景频带平均输入与误报频率分布的等级相关。分组与类别在此次计算前固定，仍属独立集事后探索，不作自然发生率或因果判断。原模型和缓存不改；执行源码 `scripts/motion_cache_diagnose.py` SHA256 `6e46c2930ca935db5fd38b9e144c17b8caf8bc18ff9d6ea2fb94e06dce76d71d`，唯一输出 `runs/motion_correspondence_20261104/cache_diagnosis_20261117/summary.json`，本地快照及日志 `/tmp/el_cache_diagnosis_20261117`，DO_NOT_RELAUNCH: YES，进程身份启动后记录。四种匹配分类单元测试1项通过；首次测试对原匹配优先顺序的错误假设已修正，未运行分析。

2026-11-17 事后补充评价完成：PID 364466 退出为 zombie，终态 `status.json complete`，耗时137.45秒；监督原验证首批重放误差0，360母场景1800变体完成，两臂450批输入/标签/valid逐位一致；C逐pair指标及两种背景分组分母与原汇总复核一致（共同命中MAE依比较对象而变化）。监督减C：弱召回+1.18百分点（95% CI −0.40至+2.80），真实停发误填+1.07（−0.37至+2.55），负像素FAR母场景等权−0.0436（−0.0556至−0.0316），H0告警均238/360。运动组、定位、强邻代理、背景明细与事后分析限制见 `SUPERVISED_INDEPENDENT_POSTHOC_20261117.md`；`summary.json` SHA256 `c0054f1ddffcf5b227853176d059930d1740f638722d5ceab46fa87840bb2e80`。未重训、未重选阈值，节点本地原预测保留，不重复运行。

2026-11-17 首次准备时 Kubernetes API DNS 超时、未连接未启动；解析恢复后核实无输出目录，再准备完成。GPU0 无占用时已启动 PID/PGID 364466，日志 `/tmp/el_supervised_independent_20261117/run.log`；启动检查进程存活、GPU 使用 1220 MiB，监督模型权重成功载入。终态前不重复启动。原验证标定和配对 bootstrap 相关 CPU 测试 2 项通过。

2026-11-17 用户授权在已用过的同一独立母场景上做事后正对应监督补充，不重训或重选阈值。A/B/C及监督模型均完成27轮、末轮epoch26/step36450；早先监督恢复控制器failed是被后续完整续训取代的历史状态。监督末检查点SHA256 `5ed6748331713b682c98dd59e9c5d4f4a95841e02ab1f45ffb635c36a226680b`、config `b72b5761569c06e4f99ee9077d1d819e9dce40ac77a7de75ef9dce40ac77a7de75ef9fe6cdcfc14243`，验证原阈值监督0.7927、C 0.7812；复用C独立预测450批，监督额外前向1800变体，逐批核验输入/标签/valid一致，采用同一母场景bootstrap及原运动组。podID4四张A100检查0MiB且无compute，计划选择GPU0；节点/tmp overlay非GPFS，可用2.8T。唯一持久目录 `runs/motion_correspondence_20261104/supervised_independent_posthoc_20261117`，本地 `/tmp/el_supervised_independent_20261117`，脚本 `scripts/motion_supervised_independent.py` SHA256 `8146dd0ba3b8acf8e18053f3323420de43be2c13d94ab0afe00c3ce28118f0bc`，从既有评价源码快照复制运行。先重放监督原验证首批logits，再核验冻结描述符与清单，期望 `inference_complete.json`、`summary.json`、`status.json complete`；失败保留，不自动重试；DO_NOT_RELAUNCH: YES。启动前再次核对GPU0；PID随启动记录。

2026-11-15 用户要求检查A100并完成冻结评价。podID4 Ready、四卡0MiB无compute；选择GPU0，UID/GID20240803，`/opt/conda/bin/python`。模型/数据来源复核：A/B已归档epoch26/step36450、27轮顺序匹配，独立清单及源状态摘要哈希不变；在复用原验证阈值0.7812前，将用C历史validation缓存首批逐logit核验同一OTA前向。已准备唯一运行 `runs/motion_correspondence_20261104/abc_independent_evaluation_20261115`，本地overlay `/tmp/el_abc_eval_20261115`，冻结源码418项manifest SHA256 `c3617758fc86ab838e660ad6fd971ca7bcc02ec68018bb3dbc16ba7774e27720`，源码src与A/B训练快照逐文件一致。控制器 `/tmp/el_abc_eval_20261115/source/scripts/motion_abc_eval_controller.py <study> <scratch> <durable> 0` 依次执行A/B验证10000-bin负像素FAR≤0.001标定、阈值冻结后A/B/C独立360母场景五变体推理、CPU配对bootstrap汇总；各阶段成功后才进入下一阶段，期望 `thresholds.json`、`independent_inference_complete.json`、`summary.json` 和控制器complete，失败保留现场不重跑。模型缓存和高频日志写本地，已完成各臂小型指标与最终汇总写持久目录。DO_NOT_RELAUNCH: YES。正式评价尚未启动，启动前再次检查GPU0及进程。

评价控制器已于2026-11-15 13:35:05 Asia/Shanghai启动，pod `huangxian-4-5877c47f64-25k2b`，PID/PGID 226563，GPU0，日志 `/tmp/el_abc_eval_20261115/controller.log`；完成、失败或日志静默均须依据进程与终态文件核验，禁止重复启动。首先检查子进程与C缓存重放、验证定阈启动。

启动核验：控制器226563及验证子进程226569存活，GPU0约1119MiB；C历史validation首批重放已通过并进入A标定，A首批缓存logits有限、shape [4,1,256,256]，数据为原validation seed4725102。仅验证阶段启动，不宣称阈值或独立推理已完成。

验证标定终态 `thresholds.json` 已冻结：A 0.7839、B 0.7816、C既有0.7812，各用38285057个验证负像素，C历史验证首批重放最大误差0；阈值文件SHA256 `47b927d83bf0dfb24f94f1156f26cdaa6d6e29692fd7f6faefdb0640c523f6d2`。控制器226563已自动进入independent阶段，子进程226966；独立结果尚未产生，不重复启动或重选阈值。

A/B/C独立推理均已结束，各臂指标文件已持久化，`independent_inference_complete.json` SHA256 `29d9b1e39e460950bd4c443799ce8134eeb74e726be72806e702c4e5c8c612ce`；控制器226563进入CPU缓存汇总，子进程227670。逐批输入一致性与配对bootstrap尚在执行，未完成前不报告最终比较，不重新前向。

2026-11-15 独立评价完成：控制器PID226563 zombie、退出码0，状态complete、总耗时483.37秒；三臂各1800变体，配对汇总逐批输入/标签/valid一致，360对、15项指标的配对差及背景组/总体负像素分母重新核对一致。最终 `summary.json` SHA256 `86d6dfe7856daf9bba022d8dfdfa1d25ebd751088b65848edc24e6cf04eb45d7`。每母场景等权弱召回A/B/C 9.44%/12.41%/11.96%，C−B −0.46个百分点（95%CI −1.58至+0.65）；真实停发误填1.94%/4.52%/3.78%，C−B −0.75个百分点（CI −1.67至−0.07）；五变体总负像素FAR 1.1765%/2.2247%/2.0110%，H0告警239/237/238对（各360对）。独立集未显示可变偏移相对固定同频的可确认弱线增益；其他指标、分组、次要比较和限制见 `INDEPENDENT_ABC_RESULTS_20261115.md`。未评估独立集正对应监督臂或扩展压力条件；独立输入和预测缓存仍在本地scratch，逐模型指标和摘要在持久目录，未清理本地副本。

2026-11-14 用户再次要求终态核查及完成后独立评价：同一podID4控制器153377已退出为zombie，`controller_status.json` 为 `training_complete_evaluation_pending`，A/B都完成。两臂各9个阶段归档逐文件SHA256与训练日志匹配，最终均epoch26/step36450、含optimizer/scheduler/AMP及四类RNG；B末轮SHA256 `c763c75aa088323715930a9b6981b0cbcdcbda61106c8cde3d04b7324e486d5c`，A为 `cf087583eb4d9de52debded203c53030c52689a0debbe52466ee496da1fb49b5`。两臂27个data_order文件均与C参考完全一致。尚未重标A/B阈值或评价独立集，训练不可重启。当前podID4四张A100均有其他计算进程，等待安全资源时先准备基于现有验证标定与评估入口的评价；用户上次明确要求回到A100池，不改变其资源选择。

2026-11-14 09:24 Asia/Shanghai：已准备 `scripts/motion_abc_evaluate.py`（先A/B验证标定、复用C验证阈值0.7812并冻结全部阈值；单独第二阶段才独立推理）和 `scripts/motion_abc_summary.py`（复用既有配对缓存指标，按预登记运动/背景组以独立母场景bootstrap，并另给负像素及H0分子分母）。阈值不可覆盖和配对bootstrap两项CPU测试通过；CPU逐项核验A/B/C模型对应的1800个冻结描述符一致，C权重SHA256 `bfe5ff9d15c9321d8dda3270b9f63809af124e14a8d2c7205f29b3300162d90f`。本次未执行模型前向，也未产生A/B验证阈值或独立集结果。复查A100 0/1/2/3分别有其他进程4868/5598/4970/1590MiB；不能将0%利用率视为空闲。下一步等待一个无进程、无预留的A100，先核验脚本/输入、制定唯一运行路径和本地scratch，再先启动验证定阈；验证终态冻结后再独立推理和汇总。保持原训练终态、不得重复启动。

2026-11-14 00:06 Asia/Shanghai 按用户要求检查A/B：podID4同一pod，控制器PID/PGID 153377存活；A训练27轮完成，B子进程163838存活并在GPU1运行，已完成epoch index0–5、正在epoch index6（第7轮）。A的epoch02/05/08/11/14/17/20/23/26共9个归档、B的epoch02/05共2个归档，逐文件SHA256均与各自训练日志中的发布校验值一致；A末轮 `epoch26.ckpt` SHA256 `cf087583eb4d9de52debded203c53030c52689a0debbe52466ee496da1fb49b5`。A的27轮、B已完成的6轮data_order均与C参考逐文件一致；两臂前32步梯度有限且观察到参数更新，首批输入/标签/mask哈希均与C一致。B最终checkpoint和控制器 `training_complete_evaluation_pending` 尚不存在，故不启动独立集评价；继续等待原控制器，不重复启动。清单及源状态审计哈希分别仍为 `1247643448cda2bb87556e2d0bf0d55240fb665a7b30d70d0448d5cdd62281fe` / `327bf3ff2c6cd92237c9e8f1e6c878c2ea764f63dcf675fe3b99533349a9a632`。下一步只在B训练与归档终态完成并验证全部27轮顺序后，冻结A/B验证阈值，再使用原独立清单统一评估A/B/C。

归档内容另行只读加载核对：A末轮epoch26/step36450、B最近epoch05/step8100，均包含optimizer、scheduler、AMP precision和Python/NumPy/Torch/CUDA RNG状态；这验证文件可读及恢复所需关键字段存在，不等同于实际恢复测试。

2026-11-13 用户要求重检恢复并继续。podID4 Ready，`/huangxian/cds` 为GPFS；原脚本及轨迹文件stat可读，1MiB写入/fsync/读回哈希通过，冻结轨迹SHA256 `8b2cd79aaa59d0f9fbc51f1aec5aaae9022a83995f9c07f5bae9355b6de968d5`与先前记录一致。A100卡0/1/2当前0MiB、无compute，卡3有其他进程；零占用不证明未预留。无法用现有主机SSH身份读取node09系统日志，本短检查不能证明长期存储稳定。CPU读取冻结轨迹的草稿已一次成功完成，结果 `background_audit_20261113/geometry_summary.json`；q=4t弱查询、完整已知非弱源块，未核验像素valid或邻线冲突，4/8秒零偏移支持分别293/293和477/477查询，16/32秒713/718和865/895；这不是严格可分结论。无GPU新作业。

独立清单冻结规则先于任何生成/预测：沿用现有 compact_motion_v1 混合背景生成参数、基准配置和SNR范围，base test seed 9813117，连续前360个母场景，每对A/B/C/D/H0，不看轨迹或分数筛选；与记录中的两组27轮训练seed、验证、旧120对、完整1440开发候选池及32压力母场景进行scene和background seed交集检查。`scripts/motion_independent_manifest.py` 只枚举描述符、不渲染不前向，输出 `runs/motion_correspondence_20261104/independent_20261113/manifest.json`，写入不覆盖。之后才审计实际生成状态和位移；不足或冲突应如实保留，不以成绩反选。轨迹统计与隔离检查仅覆盖已记录的运行，不假装对未知来源完成隔离证明。

独立描述符清单已冻结，360对SHA256 `1247643448cda2bb87556e2d0bf0d55240fb665a7b30d70d0448d5cdd62281fe`，实际仿真未运行。源状态审计预先固定：逐pair渲染五变体，失败计入申请分母且保留错误；检查母背景seed/功率、目标轨迹、B/C弱段非零、D真实停发零幅及边界、H0无源；逐弱帧统计4/8/16/32秒实际位移、目标与邻线间距/弱段幅度差、活动/未知/边界，另采用历史严格掩码审计定义的L3零偏移支持。目标全轨迹32秒绝对位移最大值 <0.25 Hz为稳定、0.25至<1 Hz为小漂移、≥1 Hz为较明显运动；仅是本生成器的描述性网格尺度分组，不称实测自然发生率或物理分辨能力。压力组仍单列，绝不按检测结果更改筛选。

清单7项源哈希已验证；CPU首pair完整五变体预检成功。准备一次podID4 CPU源状态审计，UID20240803、`/opt/conda/bin/python scripts/motion_independent_source_audit.py runs/motion_correspondence_20261104/independent_20261113`，源码SHA256 `aab6e07279616fa33142e3c4a0c7d5e684594a161fa689a9d7001cd9f99a8c1a`、2 worker、不调用模型；日志与TMPDIR/MPLCONFIGDIR使用findmnt确认非GPFS的pod本地overlay `/tmp/el_source_audit_20261113`，唯一持久终态 `independent_20261113/source_audit.json`，失败保留现场、DO_NOT_RELAUNCH: YES。即将启动，PID/PGID随后记入；清单首pair预检输出仅真值，不用于选择数据或模型。

已启动源状态审计，pod `huangxian-4-5877c47f64-25k2b`，2026-11-13 21:25:15 Asia/Shanghai（容器UTC 13:25:15），PID/PGID 151789；日志 `/tmp/el_source_audit_20261113/audit.log`。尚无终态，不得重复启动。

源状态审计已终态：PID zombie、退出码0，完整文件SHA256 `327bf3ff2c6cd92237c9e8f1e6c878c2ea764f63dcf675fe3b99533349a9a632`；360/360母场景、1800/1800变体验证成功，过渡实际应用58/请求63。按预定32秒最大位移划分稳定105、小漂移91、较明显运动164；严格来源与有效mask后4/8/16/32秒零偏移支持分别54/54、87/87、129/129、141/142查询。间距、弱段幅差、逐lag实际位移和每pair状态在结果文件；上述分层是生成器分布，不是自然样本。独立集尚未评价模型、不得因这些统计重选场景。

A/B/C准备：发现现有 `[0]` offset配置及固定读取测试可复用作B；旧matched-fixed在不同数据分布训练，不能直接当作本次匹配B。新增A0构造计划使L3原样进入相同普通decoder，其他编码器/decoder时序依赖仍保留；A0接线和既有同频读取两个CPU测试通过。两臂正式训练尚未启动；应先准备与现有C相同27轮/5400样本、实际数据顺序和last选模的独立A/B配置，验证共享初始参数、source差异、预热和本地scratch归档，再检查空卡与预留。无需重训已完成C臂或覆盖冻结模型。

已在pod本地 `/tmp/el_abc_20261113` 准备A/B配置、初始状态与已完成C的27轮顺序参考；A保留257项共同张量、B保留298项并从C对应四个lag的零偏移通道复制变化形状的相关卷积。参数量A 11,183,758、B 11,424,601、C 11,430,649，不能称完全同容量。`prepared.json`状态prepared_not_launched；last checkpoint归档逻辑的检查/不覆盖CPU测试通过，但未完成真实训练时机验证。pod `/tmp` 为findmnt显示overlay、3.3TiB空闲；A100卡2仅3MiB且无compute，卡3为其他任务。拟在卡2执行一次孤立预热 `scripts/motion_abc_benchmark.py /tmp/el_abc_20261113`，每臂8步预热+20步测量，batch4/worker4/fp16，仅诊断模型和优化器不进入训练，输出本地 `benchmark.json`，另本地记录nvidia-smi利用率；DO_NOT_RELAUNCH: YES。正式A/B训练仍未启动。

预热已启动：podID4 2026-11-13 21:32:50 Asia/Shanghai，benchmark PID/PGID 152539，GPU2；独立利用率采样PID/PGID 152540，最多60秒。日志 `/tmp/el_abc_20261113/benchmark.log`，采样 `/tmp/el_abc_20261113/gpu_utilization.csv`；尚未判定完成，不重复启动。

A100预热终态存在且退出码0：A/B诊断吞吐11.36/9.40样本每秒，数据等待均约0.0007秒，峰值显存3.02/3.59GiB、梯度有限；采样期其他进程开始占用0/1/2卡，GPU2利用率及总显存包含其他作业，故吞吐与利用率不能当独占测量。当前A100四卡均有其他compute；hx4八A40暂时0MiB且无compute，项目环境Torch2.0.1+cu117/Lightning2.0.9，`/tmp` overlay剩180GiB（已用94%）。本地A/B初始值与pod状态哈希一致，重建hx4 scratch `/tmp/el_abc_a40_20261113` 仅改变容器路径；前述pod初始化与污染预热已验证后暂存/校验/发布到 `runs/motion_correspondence_20261104/abc_20261113`，未训练。依据A100全忙回退规则，准备在hx4单卡A40 GPU5做一次A/B同一28步隔离预热，需独立结果及利用率；若后续训练在A40，与已完成C的A100硬件差异必须报告，不宣称硬件完全匹配。

hx4预热已启动：2026-11-13 21:36:02 Asia/Shanghai，GPU5，PID/PGID 756581，最多90秒利用率采样PID/PGID 756582，日志 `/tmp/el_abc_a40_20261113/benchmark.log`，独立输出 `benchmark.json`；DO_NOT_RELAUNCH: YES。尚无正式训练。

hx4预热正常终态：A/B 26.06/19.39样本每秒，batch4/worker4/fp16，峰值3.02/3.59GiB、损失与梯度有限；利用率采样含初始化等空闲间隙，不代表整轮训练均值。用户随后要求回到A100池：hx4未启动正式训练且不再采用；A40预热和准备产物保留。重新检查podID4：A100 0/1/2为0MiB、无compute，3有其他进程。按用户新指示转回A100，准备独立新scratch及校验后的快照，重新做未受并发污染的A/B预热，然后才考虑启动；不重跑已完成C或此前结果。

新A100 scratch `/tmp/el_abc_a100_v2_20261113` 的A/B初始模型及27轮顺序参考已严格验证；随后再查卡0/1/2空、3有其他compute。计划仅在GPU1执行A/B各8+20步隔离预热，原GPU2预热因其他作业并发而不可用于确定本次资源表现，故本次重测有明确原因。批量4、4 workers、fp16不变，日志及采样本地保存，终态 `benchmark.json`，DO_NOT_RELAUNCH: YES。

GPU1预热于2026-11-13 21:39:13 Asia/Shanghai启动，PID/PGID 153133；本地60秒采样PID/PGID 153134。未启动正式训练。

GPU1预热完成且退出码0；A/B 33.19/30.07样本/秒，平均数据等待0.0309/0.0273秒，峰值3.02/3.59GiB，梯度有限。采样中显存非零的16个采样点GPU利用率均值24.4%（含加载/切换，非整轮均值）；batch4、workers4、fp16与C保持一致，不能把改变预算或物理窗作为优化。冻结源码快照和两臂初始值已经hash校验后发布到 `runs/motion_correspondence_20261104/abc_a100_v2_20261113`，source manifest SHA256 `41a67ea47517acc3c01c5a4eedfaaea95733b9be336249fc7ea980c87bf36132`。

准备一次A/B串行匹配训练：podID4、单A100 GPU1、UID20240803、`/opt/conda/bin/python /tmp/el_abc_a100_v2_20261113/source/scripts/motion_abc_controller.py /tmp/el_abc_a100_v2_20261113 /huangxian/cds/exp_lite_motion_correspondence/runs/motion_correspondence_20261104/abc_a100_v2_20261113 1`；A先B后，各27轮×5400、seed42、4/worker4/fp16、相同C数据顺序及last选模。高频文件写本地overlay，每三轮检查point并暂存、核hash、发布GPFS且保留本地副本；终态 `controller_status.json` 的 `training_complete_evaluation_pending` 和两臂 `epoch26.ckpt`；当前无训练结果，任何失败保留现场，DO_NOT_RELAUNCH: YES。启动前还须重新确认GPU1空闲及快照身份；进程身份随后补记。

已启动控制器PID/PGID 153377，pod `huangxian-4-5877c47f64-25k2b`，2026-11-13 21:41:26 Asia/Shanghai，GPU1；日志 `/tmp/el_abc_a100_v2_20261113/controller.log`，A/B各自 `training.log` 位于scratch。须核查子进程、GPU占用、初始化与有限loss/梯度及实际更新；目前无训练终态，禁止重复启动。

启动核验通过：控制器153377及A子进程153383存活、world_size=1，GPU1约4079MiB；A初始状态哈希 `9fea615ebd983a40159faedffdbab794f608425dbce5380e7ffccf38a669453d` 加载一致，前32步loss/梯度有限且观察到优化器更新，首批输入/标签/mask哈希 `d0211e821e4ba5966f242a003ba11dddbae4b232f44ac9ba847e86df05e2e001` 与现有C原始训练一致。完整27轮顺序要逐轮成功后才能宣称匹配；B尚未启动，所有训练及独立评价尚无终态。

2026-11-13 用户要求在本分支继续；HEAD 与远端均为审阅基准 `2a6d127`，工作树原先干净，`exp` 为其祖先。保留既有两臂、开发集及所有负结果，不将注意力权重当作检测收益。首先做已冻结360对预测缓存的CPU背景分层，预先按清单类型分别统计H0场景告警/H0负像素FAR/五变体合计负像素FAR的分子与分母，阈值仍为各臂验证冻结值；这是开发诊断，不反选阈值或推断自然发生率。输入 `diagnostic_pool_v1/test_selected.jsonl` 与 `paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112/{control,supervised}/evaluation/cache/test`；脚本 `scripts/motion_background_audit.py`，podID4 `/opt/conda/bin/python` CPU，唯一输出 `runs/motion_correspondence_20261104/background_audit_20261113/summary.json`，输出存在即不覆盖，失败保留现场，DO_NOT_RELAUNCH: YES。该统计不进行模型前向；实际启动身份及终态另记。

背景审计已于 2026-11-13 18:06:22 Asia/Shanghai 在 pod `huangxian-4-5877c47f64-25k2b` 以 UID20240803 启动，PID/PGID 141581，日志 `background_audit_20261113/audit.log`；完整输出 `summary.json` 才是成功终态。启动前掩膜及阈值比较小样本检查通过。启动检查发现A100卡1/3被其他进程占用，本CPU作业不使用GPU。不得重复启动。

背景审计已完成，PID为zombie且退出码0、汇总终态存在，360对1800样本核验通过，H0总告警257/360与256/360和既有结果一致。white对照/监督H0告警3/106、2/106；colored 131/131、131/131；nonstationary 123/123、123/123。逐组负像素分子分母、像素加权与pair等权区别、哈希和限制见 `BACKGROUND_AUDIT_20261113.md`；不把开发组结果用于重选阈值。代码路径复核和A/B/C职责见 `CONTINUATION_REVIEW_20261113.md`。

后续准备的只读轨迹统计脚本 `scripts/motion_geometry_coverage_audit.py` 仍是未完成草稿：预设4秒查询锚点、完整非弱活动源块，单独计连续位移与零偏移软支持，尚无实际结果或有效掩码/邻线冲突核验。2026-11-13 18:10左右podID4中启动命令因脚本路径 `ENOENT` 未进入Python；随后pod内对既存 `geometry.jsonl.gz` 的stat在5秒超时，宿主NFS视图仍可见文件。node09直接SSH的DNS不可解析，IP访问认证失败；未取得系统日志，不断言故障根因。无轨迹审计进程或产物，不把该草稿列为完成。下一步先检查pod挂载/存储恢复与脚本、输入哈希，验证规则和频率原点后再执行一次；再冻结独立母场景和源状态审计，落实A/B/C匹配训练及统一评估。不得重复既有训练或绕过A100资源优先规则；目前没有独立测试或A/B/C匹配训练结果。

同次检查中pod挂载 `/huangxian/cds` 的文件系统为GPFS，目录列表对三个既存脚本返回 `Stale file handle`；因此不只是新文件可见性问题，但尚无node09系统日志确认其成因或影响范围。终止的仅是本次只读检查的kubectl会话，不涉及其他作业。

独立工作树从 3b44d40 出发，原工作区保留。阶段记录、路径及旧产物身份见 REPORT.md。

原360对已完成生成和严格源几何审核：66对具备合法可分的非弱源，其中只有8对有至少1 Hz可用位移。按用户要求先补数据覆盖，不能据此扩训。

下一步先使用同一生成分布，从1440个事先固定的场景种子中按几何元数据分层选至多360对；不读取模型输出，不调整漂移参数。新增1080个C场景CPU重建；原360对逐线结果复用。命令 `scripts/motion_evidence_pool.py runs/motion_correspondence_20261104`，podID4，两个CPU worker，不占GPU；先写 plan.json，结果写 diagnostic_pool_v1，禁止覆盖。DO_NOT_RELAUNCH: YES。终态 complete.json；若失败保留现场定位，不盲目重启。

已启动 pod `huangxian-4-5877c47f64-gttbr`，父 PID/PGID 181878，worker PID 181956、181959，终端会话 66920。

候选池完成，84.8秒；1440对中严格来源可分的较大／小／静态位移组分别32／83／153对，按预登记取30／70／70并补足360对。选择完全基于真值几何，样本并非自然分布。开始 `scripts/motion_evidence_selected.py runs/motion_correspondence_20261104`，复用原有已审核对，仅重建新入选对的五变体；2 CPU worker，计划写 `variant_audit_plan.json`，终态 `variant_audit_complete.json`，DO_NOT_RELAUNCH: YES。

五变体审核完成：原256对复用、新104对重建，33秒。发现卷积标称采样锚点 (4t,2f) 不同于原诊断块中心 (4t+2,2f+1)，监督已改按锚点构造；冻结的事件清单不改变。需用相同已保存逐线轨迹重核锚点，然后 `scripts/motion_evidence_anchor_masks.py runs/motion_correspondence_20261104` 仅重建360个 C 输入以核验实际 valid mask；2 CPU worker，不做模型前向，计划/终态 `anchor_masks_plan.json` / `anchor_masks_complete.json`，DO_NOT_RELAUNCH: YES。若无该核验，135对及24对 >=1Hz 只是几何上界。

A100 最近检查四张均有其他任务，无训练启动。完成数据合同、监督集成和性能验证后再核验资源；若依然占用，不迁移到其他GPU启动长作业。

锚点 valid mask 审核完成：135对有严格可分非弱源，24对至少一次位移≥1 Hz，1020查询－lag；完整结果在 `runs/motion_correspondence_20261104/diagnostic_pool_v1/anchor_masks_complete.json`。目前 18 项 CPU 测试通过，开启辅助损失在小模型上有 Q/K 和共享尺度梯度，关闭时预测逐位一致。四 C 样本目标生成约2.8秒，下一项是按相同真实样本验证 CPU 加速，不改变目标语义，然后待 A100 空闲完成全步测速与训练配置；尚未启动正式训练。

2026-11-05：Numba可选编译路径，保留无依赖回退。16个固定真实元数据样本、4批共18658正查询，目标、mask、计数、损失及梯度逐位一致；目标构造中位2.5875秒降为0.00681秒/批，首次编译1.62秒。19项测试通过。podID4其他 runtime 占GPU0/1/2，其任务记录只分配0/1/2；GPU3显存0且无进程。现进行一次隔离训练步测速，GPU3、4 loader workers、预热20+测量100步、完整数据/传输/前向/目标/反向/更新，命令 `scripts/benchmark_motion_supervision.py runs/motion_correspondence_20261104/benchmark_20261105`；独立模型优化器不用于正式训练，预期终态 throughput.json。DO_NOT_RELAUNCH: YES。

测速父 PID/PGID 232370，kubectl session 82682。

测速已终态完成：A100 GPU3，28.72样本/秒，步中位0.1239秒、P95 0.1962秒，峰值3.77GiB；数据等待0.01184秒、传输0.00078、前向0.04296（含目标0.00595）、反向0.07694、更新0.00675，逐步同步和有限值检查令该值为诊断吞吐。准备唯一一组两臂：27轮、5400条/轮、同一已保存 shared 初始模型、seed42、相同新数据配置和批顺序；仅辅助监督开关及0.002权重不同，逐臂last checkpoint与validation FAR≤0.001分别标定后冻结，使用锁定360对测试及旧分布回归。单卡顺序control→supervised，防止干扰runtime。计划脚本 `scripts/motion_supervision_experiment.py`，输出 `runs/motion_correspondence_20261104/paired_supervision_20261105`。启动前冻结源码与配置并核查恢复材料；所有训练 DO_NOT_RELAUNCH: YES。

2026-11-05 已启动唯一配对控制器，podID4 GPU3，PID/PGID 232807，`scripts/motion_pair_controller.py runs/motion_correspondence_20261104/paired_supervision_20261105`。按顺序各运行一次训练和冻结评估、第二臂启动前检查 GPU3 空闲；日志各臂 training.log，控制状态 controller_status.json，正常终态为两臂 evaluation/complete.json 与控制器 pair_evaluation_complete。异常不重启；DO_NOT_RELAUNCH: YES。

control child PID 232809，前32步启动审计 normal：共同初始化状态哈希 `745a1f5c...4bd45` 精确匹配，样本epoch=0，有限loss/梯度和实际参数更新均通过，显存峰值约3.86GiB。尚无终态结果。

为避免高频轮询，准备一次进程退出事件监听 `scripts/motion_pair_completion.py <pair> 232807`：仅当控制器以 pair_evaluation_complete 终态退出时，使用两臂缓存执行 pair 等权、bootstrap 及现有时序统计，CPU运行，输出 pair_results/complete.json；失败不自动重试。DO_NOT_RELAUNCH: YES。

第一次监听 PID 233042 因容器 Python3.9 无 `os.pidfd_open` 立即失败，原 completion.log 保留；不影响训练。已改用 Linux x86_64 的 pidfd_open 系统调用兼容封装，重新启动一次监听并另存日志。仅修监听器，训练禁止重复启动。

修复后监听 PID/PGID 233095 已进入睡眠等待，日志 `completion_pidfd_fixed.log`；控制器及 control child 均存活。

control 已完成 epoch00/01（每轮5400样本与顺序摘要保存），首轮含验证约286秒；以此估算两臂需要数小时，禁改预算。训练期间一次独立10秒 `nvidia-smi dmon` SM百分比为 0/0/19/0/0/0/20/9/0/65，均值11.3%，未区分训练与验证，不能解释为完整训练阶段的平均利用率。初始隔离测速未记录利用率；保持实际测量限制。

额外CPU fallback测试第一次启动时共享 TMPDIR 出现 `OSError 116 stale file handle`，训练控制器及日志仍正常；随后同目录临时文件写入成功，针对性测试重试通过。实际概率损失到 logits 的梯度也逐位一致；训练未重启。需留意共享存储，异常按原终态检查处理。

阻塞：随后控制器 PID 232807 及监听 PID 233095 均为 zombie，control child 232809 消失；训练/控制日志没有 traceback，状态仍为 running 且已过期，无评估终态。同期其他 3d_query 任务 supervisor 也退出、四张GPU进程清空；pod 未重启、容器 cgroup OOM kill=0，先前 GPFS stale handle 是否相关未知。完整观察和 checkpoint 身份见 `runs/motion_correspondence_20261104/paired_supervision_20261105/interruption_20261105.json`，不覆盖原状态/日志，不启动监督臂，不自动重跑。

control last.ckpt 可读：epoch index 1、global_step 2700，optimizer/scheduler/AMP/RNG齐全。只读恢复预检 `scripts/motion_resume_preflight.py` 核验了完整轮末 Lightning 进度修正不改变模型、optimizer、scheduler、AMP和RNG；记录 `recovery_preflight.json`。这不是运行时实际恢复验证；中断发生在epoch2进行中，只有前两轮作为已完成进度。下一步需先查明共享环境异常和资源可用性，再制定独立输出的完整状态恢复、顺序校验及监督臂衔接；不得从头重复训练。

用户明确要求检查后从完整checkpoint恢复。2026-11-05重新检查：pod仍Ready、重启数0，GPU0–3均0MiB/无compute，旧子进程不存在；其他任务记录确认同期D47出现SIGBUS，原因未明。共享存储在50秒内11次1MiB写入/fsync/映射/哈希全部通过，旧checkpoint哈希及冻结源码377项均匹配；这只是有限短时稳定证据。已准备 `paired_supervision_20261105/recovery_20261105`：原checkpoint epoch1/step2700，下一epoch2，末epoch26/step36450；恢复完整模型/optimizer/scheduler/AMP/RNG，并在on_train_start强制校验；原epoch0/1顺序摘要复制进新reference，恢复后每轮补充，监督臂对照全部27轮顺序。配置/源码已冻结，原运行及其日志/权重只读保留。GPU3串行，先完成control评估再运行supervised，原validation FAR阈值规则不变。

准备启动 `scripts/motion_resume_pair.py controller runs/motion_correspondence_20261104/paired_supervision_20261105/recovery_20261105`；podID4、GPU3、UID20240803、`/opt/conda/bin/python`，单卡、4 loader workers、独立控制/训练日志。预计数小时，终态两个 evaluation/complete.json 和 controller_status.json 的 pair_evaluation_complete；任何异常不自动重试；DO_NOT_RELAUNCH: YES。

已启动恢复控制器 PID/PGID 235562，等待恢复验证和前32步检查；不得从头启动或重复启动。

恢复child PID 235635，`control/resume_verified.json` 验证epoch=2、global_step=2700，checkpoint模型与optimizer/scheduler/precision哈希精确恢复，RNG非空且已恢复；`startup.json` 记录2732步正常、梯度有限、参数更新及epoch=2。监督臂启动后会逐轮匹配全部27个参考顺序摘要；当前尚不能宣称已完成配对顺序验证。

待启动一次事件监听 `scripts/motion_pair_completion.py <recovery-dir> 235562`，控制器成功终态后CPU缓存汇总并出固定规则图，DO_NOT_RELAUNCH: YES。

事件监听 PID/PGID 235784，日志 recovery_20261105/completion.log；监听失败不重启训练，输出 pair_results/complete.json 才表示汇总完成。

2026-11-05 用户要求一次性核对终态、不重复启动或持续轮询。核对结果：recovery 控制器 PID235562 与监听 PID235784 均为 zombie，child PID235635 不存在；controller/status 文件仍写 running/training，属陈旧状态。GPU计算进程为空，pod重启数0、容器OOM kill=0；训练日志停在 epoch index 10 开始，未见 traceback。参考顺序 epoch00–09 共10轮，恢复控制臂 last.ckpt 可读，epoch index 9、global_step 13500，包含 optimizer、scheduler、AMP及Python/NumPy/Torch/CUDA RNG；checkpoint时间 2026-11-05 11:41:41 Asia/Shanghai。supervised 未开始，两个评估 complete.json 与 pair_results/complete.json 均不存在。保存全部原状，不启动或恢复；此次用户只授权检查及已完成时汇总，结果尚未产生。

2026-11-05 用户要求先定位两次退出并检查环境。以进程所属UID读取 `/proc/<pid>/stat`（容器root读取受ptrace权限限制，退出码显示0）证实第一次控制器/监听及第二次控制器/监听四个僵尸进程的原始exit_code=30720，即Python退出码120；训练子进程已被回收，退出信号无法从这些记录取得。Python在关闭阶段的输出流错误可导致120，但缺少对应异常栈，尚不能把该机制当作根因。已有独立 pytest 记录 GPFS `ESTALE`，同节点另一作业 runner 记录 SIGBUS，相关性存在，因果未确认。pod重启数及cgroup OOM kill均为0，现有旧作业无活进程，GPU0–3空闲。开展有界长句柄/fsync/mmap及GPU3只读稳定性验证，不改其他任务；不凭短时成功宣称长期稳定。

有界健康测试已启动：podID4 UID20240803，GPU3，仅小张量有限检查；19次间隔10秒（约180秒）持久打开 checkpoint读取句柄/日志句柄及4MiB mmap，逐次校验、fsync与GPU同步，数据写独立 `runs/motion_correspondence_20261104/health_canary_long_20261105`，exec会话48995；终态complete.json，失败不自动重复。DO_NOT_RELAUNCH: YES。

本次180秒测试通过；GPU3当前0MiB、无compute、volatile不可纠正ECC计数0（退役页pending不支持）；pod restart=0、cgroup OOM kill=0。测试期间持久文件句柄、checkpoint部分读取、mmap/fsync及小GPU运算均成功，但过去50秒检查也通过、正式运行仍于约40分钟后中断，故不能排除间歇性存储故障。容器无GPFS节点日志；当前Kubernetes service account无集群级pods列表权限（Forbidden），namespace无该pod事件；根因仍不可确认。实验中证明Python3.9结束时stdout flush失败可产生退出码120，但本作业无对应异常栈，只能支持假设，不能认定直接原因。

第10轮末checkpoint SHA256 `f6acdf63601672995bde529b7b3ec4ceac50ce942c3b29a65f66c22b4ac17314`，只读完整恢复预检通过；已预备独立 `recovery_20261105/recovery_epoch10_20261105`，从epoch index10/step13500继续至index26/step36450，前10轮顺序摘要已复制，后续仍须与监督臂核对。预备不等于训练启动。用户要求确认可安全恢复，鉴于两次异常根因未明且短期通过曾产生假安全感，本轮未启动；需要节点GPFS/系统日志或可靠的存储故障修复/稳定性证据后再复核资源并启动。保留两次原产物和现有配置，DO_NOT_RELAUNCH: YES。

2026-11-11 通过现有SSH密钥与已保存指纹只读登录node09，读到 `/var/adm/ras/mmfs.log.latest`：2026-11-05 10:47:36 与11:46:29两次失去GPFS集群成员关系并卸载文件系统，分别10:47:52与11:46:37重挂；第二次另记Recovery Log I/O failed。这是两次训练中断的强相关环境事件，但子进程直接退出机制仍无证据。2026-11-11 至15:51:46当天已有7次成员关系丢失和卸载，故共享存储仍不稳定；普通用户无法运行mmhealth/mmgetstate，也无系统journal权限。依据用户明确条件不恢复、不启动；请存储维护方先修复GPFS/RDMA/集群成员关系并提供持续稳定证据。只读日志来源、每日次数及不确定性见 `GPFS_INCIDENT_20261111.md`。

2026-11-11 16:43 Asia/Shanghai 用户要求重新检查与分析原因：node09 `/var/adm/ras/mmfs.log.latest` 当前指向 `/var/adm/ras/mmfs.log.2026.11.04.00.34.16.node09`。最近一次成员关系丢失仍为当日15:51:46，15:52:02重挂；当日累计7次，11月4–11日分别11/13/7/21/10/20/8/7次。15:50:05/07两条RDMA send `IBV_WC_RETRY_EXC_ERR`，随后多个 quorum node 无响应，15:51:46卸载；已支持RDMA/GPFS集群通信链路异常但未证明物理根因。GPU0–3空闲、无训练进程、pod restart=0；checkpoint哈希依然 `f6acdf63601672995bde529b7b3ec4ceac50ce942c3b29a65f66c22b4ac17314`。距离最近一次卸载不足一小时，明显不足以确认持续稳定，按用户条件未启动恢复；等待维护方修复与稳定证据，不持续轮询。

2026-11-11 17:54 用户要求按环境已修复继续。启动前的实际 node09 GPFS日志与该假设冲突：17:46:45、17:49:30各出现RDMA send `IBV_WC_RETRY_EXC_ERR`，随后quorum节点无响应，17:48:12和17:51:31两次失去成员关系并卸载，分别17:48:18和17:51:38重挂；当天累计9次。GPU0–3空闲、未发现本任务活进程，第10轮末checkpoint哈希仍一致，但最近一次故障距检查仅约3分钟。为保护数小时训练进度及其他作业，不把“默认已修好”当作覆盖新故障事实，未启动或持续轮询；请维护方确认修复GPFS/RDMA后继续使用已准备的epoch10恢复配置。

用户随后明确要求在Kubernetes单A40推进：podID1/2/3共享node06同一GPU UUID `GPU-b7a480e8-6033-7cdf-a551-9119ad539575`，初查0MiB/无compute；podID1 Python3.10/Torch2.0.1 CUDA11.7/Lightning2.3.3缺kaldiio。仅在 `runs/motion_correspondence_20261104/a40_compat_preflight_20261111/overlay` 隔离补齐原版本kaldiio2.17.2、timm0.6.5、Lightning/Fabric2.0.9、torchmetrics1.2.1、lightning-utilities0.15.2，不改全局环境。A100与A40两容器三个epoch共30个固定样本的输入/标签/mask/连续轨迹逐位一致；A40目标与梯度预检通过。第一次小批预检缺timm，第二次发现原持久TMPDIR绝对路径过长致AF_UNIX socket失败；该预检独有PID/PGID4168986及其子进程已定向终止，GPU释放。以 `/tmp/el_a40_20261111` 指向同一持久tmp的短符号链接重试后，独立8步实际恢复检查通过：epoch10/step13500，optimizer/scheduler/AMP/RNG恢复核验，有限梯度和实际更新；正式checkpoint只读，输出 `restore_smoke_shorttmp/complete.json`。该检查不证明长期GPFS稳定，node06容器仍挂载同一GPFS集群；当前正式训练尚未启动。

按用户要求已为A40准备独立 `paired_supervision_20261105/recovery_20261105/a40_20261111`、冻结 `motion_a40_pair.py`、配置、source及overlay manifest：第11轮起、末轮27，前10轮顺序不重跑；单卡顺序对照/监督、冻结阈值与评估规则不变，前10轮A100、后续A40的硬件差异须报告。准备后复查node09 GPFS日志，18:02:57/18:03:27 RDMA错误、18:04:12再失去成员关系并卸载，18:04:19重挂；node06是否同期失联未直接取证（SSH公钥认证被拒），但A40容器使用同一集群，无法据此确认用户原先要求的共享存储持续稳定。未启动正式训练或监控；DO_NOT_RELAUNCH: YES。GPU预检终态成功，当前状态应重新检查后再启动。

2026-11-12 16:34 Asia/Shanghai 用户要求检查存储并等待A100四卡释放后训练。node09 最新日志 `/var/adm/ras/mmfs.log.2026.11.12.10.02.06.node09` 显示12:06:16–12:06:57多条 `IBV_WC_RETRY_EXC_ERR`，12:07:59无法联系quorum、失去集群成员资格并卸载，存储故障当天仍复现，最近约4小时无同类记录不等于确认修复。podID4已更换为 `huangxian-4-5877c47f64-25k2b`，四张A100均被其他进程占用36–39GiB、利用率86–97%，未干扰。原完整checkpoint仍在，未恢复训练。现有配置 `devices: 1`、batch 4，`ReadoutRunAudit.on_fit_start` 明确要求world_size=1，四卡须先解决每卡batch、分布式样本顺序与审计、rank RNG和完整checkpoint恢复、只由主rank写入及评估的兼容，并验证保持有效batch和预算；不能直接改devices=4启动。基于既有“不持续轮询”要求本次未安装后台轮询器；待GPFS稳定和四卡空闲后完成适配及预检再启动，不重跑前10轮，DO_NOT_RELAUNCH: YES。

2026-11-12 17:14 用户要求重检存储和单卡恢复。前次17:11共享路径stat及记录写入卡住，训练未启动；现在共享路径重新响应，1MiB写入/fsync/读回哈希通过，node09日志最近成员丢失仍为12:07:59；短测不能证明长期稳定。podID4 `huangxian-4-5877c47f64-25k2b` 四卡0MiB且无compute，本任务无活进程。准备采用 `recovery_20261105/recovery_epoch10_20261105`，GPU3，UID20240803，`CUDA_VISIBLE_DEVICES=3 /opt/conda/bin/python scripts/motion_resume_epoch10.py controller <恢复目录>`；读取control第10轮末完整checkpoint，后续control与supervised依次训练及冻结阈值评估，参考顺序逐轮核验；仅成功终态触发缓存汇总。源码与checkpoint核验，独立日志，异常保留现场不自动重试，DO_NOT_RELAUNCH: YES。

首次kubectl exec返回API到node09 DNS解析失败，已确认命令未进入容器且无controller_status，随后无害exec成功后启动一次：controller PID/PGID 6683；进程退出事件触发的缓存汇总监听PID/PGID 6836，日志为恢复目录 `controller.log` / `completion.log`。须检查control `resume_verified.json`、`startup.json` 及GPU进程，评估和汇总终态分别是两臂 `evaluation/complete.json` 与 `pair_results/complete.json`；不能仅凭控制状态断定成功，DO_NOT_RELAUNCH: YES。

启动后一次检查：control child PID 6764，GPU3约4936MiB；`resume_verified.json` 确认epoch index10/step13500及optimizer、scheduler、AMP哈希匹配，随机状态已恢复；`startup.json` 至step13516的loss/梯度有限且参数确有更新，训练数据epoch=10。监督臂尚未进行，跨臂完整数据顺序尚待逐轮核验；后续按用户要求不持续轮询。

2026-11-12 19:31 按用户要求一次核对：control完成epoch index26/step36450及冻结FAR评估，阈值0.7812，产物在 `recovery_epoch10_20261105/control/evaluation`。supervised在运行中失败，`status.json` 为 `OSError(116, 'Stale file handle')`，controller因子进程失败终止；两臂终态/配对汇总尚不齐，未生成配对结果、未重启。supervised `last.ckpt` 可读，epoch index10/step14850，optimizer、scheduler、AMP及四类RNG状态齐全；data_order已有epoch00–10。node09 `/var/adm/ras/mmfs.log.2026.11.12.10.02.06.node09` 19:24:41及19:26:15 RDMA retry错误，19:26:19再次失去成员并卸载，时间与作业故障相近，不能证明子进程每一直接退出路径；当前无相关活进程或GPU compute。保留全部checkpoint、缓存、日志和失败状态；等待用户下一步指示，禁止重跑或将单臂评估称为配对结论。

2026-11-12 19:38 用户要求恢复监督臂：node09日志最新成员丢失仍19:26:19，短时1MiB fsync/读回通过，不证明长期稳定；A100 GPU0–3空闲。新 `scripts/motion_resume_supervised11.py` 在原骨架上恢复监督臂，读取epoch index10/step14850完整checkpoint SHA256 cd63f7b37f0d23fe00b3f3ba517e307985a335bdfd0cedbf9ca895fe9aa3ab05；已验证前11轮数据顺序均与control参考一致及原383项源码哈希，保留旧产物。独立目录 `recovery_epoch10_20261105/supervised_resume11_20261112`，control链接已完成评估，supervised独立续训至epoch26/step36450，逐轮核对顺序，再原规则标定评估及缓存汇总；GPU3 UID20240803，`CUDA_VISIBLE_DEVICES=3 /opt/conda/bin/python scripts/motion_resume_supervised11.py run <目录>`，终态 `pair_results/complete.json`；发生异常保留、不自动重试，DO_NOT_RELAUNCH: YES。

已启动监督臂 PID/PGID 15211，日志 `supervised_resume11_20261112/training.log`。启动后一次检查：`resume_verified.json` 确认epoch index11、step14850，模型和optimizer/scheduler/AMP及RNG恢复核验通过；`startup.json` 至step14882有限loss/梯度、参数更新正常；GPU3约4936MiB。配对训练、冻结阈值评估和缓存汇总尚未完成。按用户要求不持续轮询，不重复启动。

2026-11-12 21:16 一次终态核对：监督臂完成epoch26/step36450，验证阈值0.7927；control阈值0.7812，两个evaluation终态及 `supervised_resume11_20261112/pair_results/complete.json` 均存在，缓存汇总无新增前向，27轮顺序摘要全部匹配。360对新诊断集弱召回11.17%→11.61%，配对差+0.44个百分点（95%CI -0.80至+1.67）；目标活动覆盖9.22%→9.84%（差+0.62个百分点，CI +0.20至+1.03）；真停发误填6.27%→6.29%。旧分布120对弱召回28.33%→26.77%，差-1.56个百分点（CI -3.75至+0.42），总线覆盖下降、最长漏检变长；不能断言跨分布稳定联合收益，保留对照基线。来源可分135对、至少1Hz可分24对。图与详细配对区间在pair_results。为使宿主机与容器均可读，完成后将本次control链接由容器绝对路径改为指向同一目录的相对链接，未改评估内容。

上次监督臂失败的直接操作无法定位：进程命令是 `scripts/motion_resume_pair.py run <supervised目录>`，status记录 `OSError(116, 'Stale file handle')`，持久training.log停于epoch10开始，无错误堆栈；因此不能指认具体open/write/rename或某条训练命令导致GPFS故障。node09日志19:24:41/19:26:15 RDMA retry错误，19:26:19成员丢失及卸载，19:26:28重挂，支持基础设施通信故障与训练中断相关，不证明物理根因。后续应由IT核查对应RDMA、GPFS服务/quorum及网络日志；恢复前需长期健康证据；运行保留轮末完整checkpoint和独立日志，若使用经允许的节点本地暂存需明确持久化与故障恢复语义，不能把短测或重挂视为修复。

按用户要求只读已有缓存分析机制：正式缓存没有候选权重、Q/K、V或融合特征，只能评价输出，不能确定同线选择改善或证据传递。预先锁定的135可分pair弱召回8.09%→7.85%，可归属双线4.88%→4.75%，两项配对区间跨零；≥1Hz可分24对的可归属双线6.77%→1.56%，该层小且pair级入选、并非每帧都可分。记录及唯一下一步的有界冻结重放提案在 `PAIRED_CACHE_MECHANISM_20261112.md`；未新增前向或训练。

2026-11-12 用户授权两臂有界冻结机制重放。仅根据先前冻结的360对清单和锚点几何选10对（较大位移可分4、小位移可分4、无合格来源2，按清单顺序、不读预测），含A/B/C/D/H0五变体，选择与来源 `runs/motion_correspondence_20261104/paired_mechanism_replay_20261112/selection.json`；两臂按缓存原批次一次编码，先验原logits，固定drift、V、lag和confidence，仅offset0复用mixer/decoder；源分离统计要求合法七偏移共同支持，全图输出含边界并标注。A100 podID4 GPU3，`scripts/motion_paired_mechanism_replay.py run <输出目录>`，预期 `complete.json` 与 `evidence.json`，失败保留现场不得重启，DO_NOT_RELAUNCH: YES。

重放完成：两臂各16批原logits与缓存及decoder重放逐位一致，原lag/V/drift一致，100个变体事件、74条两臂严格查询记录，详见 `PAIRED_REPLAY_RESULTS_20261112.md` 和输出 evidence.json。监督组4/8/16秒同线支持权重及Q/K排序在该样本上改善，32秒Q/K排序不一致；原读取与offset0两臂弱召回、停发误填在10对上无变化，监督组一帧邻线命中变化。37个严格查询中36个offset0仍属于同线软支持，因而干预难区分有用运动读取，不能断言融合失败。下一步唯一建议先对全部冻结轨迹做零偏移不在同线支持且全线可分的几何覆盖审计；不自动训练。

已复用360对冻结轨迹和实际有效掩膜完成零偏移覆盖审计：严格有效1020查询-lag、135对中，offset0不在同线支持仅16查询-lag、跨lag去重8对，4/8/16/32秒分别0/0/3/13查询、0/0/2/7对；边界和排除原因按lag见 `ZERO_OFFSET_COVERAGE_20261112.md` 及 `diagnostic_pool_v1/zero_offset_coverage_20261112.json`。脚本重建原几何集合并验证掩膜子集，未运行模型或训练。仅提出先离线检查旧1440候选池其余1080对并对几何合格候选核验掩膜的最小补充方案，尚未执行。

2026-11-13 已完成其余1080对离线几何审核及候选实际掩膜核验：7个新增pair、15个query-lag通过，4/8/16/32秒分别0/0/2/7对，其中16秒上升2对，32秒上升3、下降4对。合并旧360对去重共15对、31个查询，短lag仍无合格事件；新增清单和逐lag/方向数冻结于 `ZERO_OFFSET_ADDITIONAL_MANIFEST.json`，分析及既有实验进展见 `REMAINING_POOL_RESULTS_20261113.md`；完整运行数据在 `runs/motion_correspondence_20261104/zero_offset_remaining_20261112`。原360对几何逐pair完全复算一致，7个候选掩膜均通过；CPU两worker，未做模型前向或训练。下一步仅提出需另行确认的有物理依据压力事件方案，不自动生成或训练。

2026-11-13 用户授权固定两臂模型和背景的有界机制压力测试及训练曲线，不训练。已有1440池15对无法覆盖4/8秒；冻结独立32对合成事件（4/8/16/32秒×上下行×4 seed），每对A/B/C/D/H0共享噪声，4秒弱化、3Hz局部变化、对应斜率0.75/0.375/0.1875/0.09375 Hz/s、邻线4Hz；较大运动为机制压力假设，非实测分布。清单及规则 `runs/motion_correspondence_20261104/pressure_replay_20261113/selection.json`，只用事件相位和时间范围选seed，未读模型输出；运行前核验原缓存logits、逐场景验证几何/掩膜。一次FP32有界前向及固定lag/V/confidence的offset0重放，脚本 `scripts/motion_pressure_replay.py run <目录>`，A100 podID4 GPU3，预计产物 `evidence.json` / `complete.json`，任何失败保留不自动重启，DO_NOT_RELAUNCH: YES。训练曲线 `runs/motion_correspondence_20261104/training_curves_20261113/curves.{csv,png}` 为分段日志同batch seg+0.05local采样均值与val 0.5门限指标，不是全epoch训练精确均值；监督臂第11轮日志只记录198采样batch。

压力重放已启动 PID/PGID 31532，日志 `pressure_replay_20261113/run.log`，先核验缓存复现及逐场景输入合同，后分析终态；不得重复启动。

压力重放32对完成，旧缓存两臂logits逐位复现、模型状态未变。监督组4/8秒同线支持权重10.1/28.8%、邻线68.4/33.4%，相应lag权重0.48/0.03%；16/32秒同线支持67.3/82.2%，各lag仅8对。正常对offset0在C弱召回监督79.69%/77.34%（配对差+2.34个百分点，95%CI 0至5.47），真实停发D误填89.06%/89.06%；对照D误填90.63%/91.41%，表明本4秒停发压力条件下风险但不可外推。A全时段覆盖高、B/C弱检测偏容易、各特征范数变化不能证明V来源或层间衰减。完整设定/因果边界/曲线及唯一下一步见 `PRESSURE_REPLAY_RESULTS_20261113.md`；未新训练、未改阈值。下一步建议仅先做冻结上下文修正去除干预，查停发误填来源，不自动执行。

2026-11-13 用户授权两臂32对同压力事件的L3上下文修正移除干预；重用原selection、checkpoint/config哈希和两组冻结阈值，核验每个事件的原输出时序/弱命中结果与查询概率，保留同次L3 drift及其余decoder输入，仅将skip混合输出替换为drift，移除整个mixed-fused修正（不等价于仅去除跨频读取）。原压力完整logits未保存，不可宣称逐位复现整个压力logit。A100 podID4 GPU3，脚本 `scripts/motion_pressure_no_context.py <旧压力目录> <新输出目录>`，终态 `complete.json`、`evidence.json`，失败保留现场、不自动重启，DO_NOT_RELAUNCH: YES；不训练。

干预进程 PID/PGID 87916，日志 `runs/motion_correspondence_20261104/pressure_no_context_20261113.log`，等待一次终态；不得重复启动。

干预未完成：PID87916先处于D等待，随后为zombie，UID视角 `/proc/87916/stat` exit_code=30720（Python退出码120）；GPU计算进程已退出。新输出目录只有 `launch.json`，日志为空，无 `evidence.json` 或 `complete.json`，因此没有干预结果，不能判断停发误填的依赖。node09 `/var/adm/ras/mmfs.log.2026.11.12.10.02.06.node09` 同期09:04:37、09:04:45及09:06:07出现RDMA retry错误，09:06:18失去成员并卸载，09:06:25重挂；时间相关，直接失败调用和物理根因不可由现存日志断言。保留失败目录和原压力数据、两臂checkpoint；近期反复GPFS异常，不自动重启或持续轮询。原实验仍未保存完整压力logits，后续恢复也只能先核验既存逐事件指标和查询概率，不可声称逐位复现整图。

2026-11-13 对齐本次和11月5/12日事故：节点日志均出现RDMA重试失败、GPFS成员丢失及卸载/重挂；仅11月12日监督臂明确记录 `OSError(116, 'Stale file handle')`，本次日志为空且退出码120，不能断言应用层异常相同。各次原始日志、行号、作业路径及IT排查信息见 `GPFS_INCIDENT_ALIGNMENT_20261113.md`，未重新运行作业。

2026-11-13 10:51 用户要求共享存储恢复且GPU空闲时续做同一压力干预；node09日志最近10:08:21成员丢失、10:08:27重挂，此后约43分钟未再见同类记录；当前1MiB读写fsync哈希通过但不证明长期稳定。A100 GPU0–3空闲、原PID87916为zombie、无活干预；不覆盖旧失败目录，使用 `pressure_no_context_retry_20261113`，A100 podID4 GPU3、相同 `scripts/motion_pressure_no_context.py` 与已冻结事件/两臂checkpoint/阈值，一次只读推理，期望终态evidence/complete，失败保留不自动重试，DO_NOT_RELAUNCH: YES；无训练。

干预重试PID/PGID 97457，日志 `runs/motion_correspondence_20261104/pressure_no_context_retry_20261113.log`，等待本次终态核验。

重试终态完成：32对、两臂64次原事件时序/弱命中核验通过，选定查询概率最大差0，decoder自身重放逐位一致；原压力全图logits未保存不能声称全图逐位复现。固定阈值下去除整个L3时序修正，对照D停发误填90.63%→52.34%、监督89.06%→70.31%，但A清晰覆盖98.97%→60.79%/97.49%→67.21%、C弱召回90.63%→65.63%/79.69%→47.66%；表明该修正对部分误填有因果贡献且对目标检出重要，不能直接关闭，也不能把效应归因单一对应或融合。仅适用于合成压力条件；未训练。详情 `PRESSURE_NO_CONTEXT_RESULTS_20261113.md`，完整摘要位于 `pressure_no_context_retry_20261113/summary.json`。

2026-11-13 用户要求只用已有缓存核对停发/弱化输入、分割响应及边界；压力干预仅有逐事件结果，无逐帧输入/预测logits，不凭空解释残余频点。计划读取正式冻结360对评估清单前32对（不看预测选取）的B/D两臂缓存，重现raw每帧min-max、原冻结阈值的独占匹配、目标/边界掩膜并逐pair汇总；只读缓存、CPU，不导出大量特征，不进行模型前向或训练，结果 `runs/motion_correspondence_20261104/offline_off_audit_20261113`，DO_NOT_RELAUNCH: YES。

缓存核对完成：32对351已知停发帧的目标格均有效且标签为0，64个邻接边界目标格均masked；B/D同帧raw-minmax目标±1Hz局部峰逐pair平均绝对差0.00270，两臂原分割目标±2Hz局部峰平均绝对差约0.00051/0.00047。正式原模型D误填各2/32对；停发32秒的p17在停发第9帧仍误填，不能只归咎边界。另复用原压力去修正逐pair计数：对照12/32、监督19/32 pair停发四帧全误填且配对B弱化四帧全命中；同pair相关仅为描述性，压力缓存无逐帧输入/去修正logits，不可跨数据集归因。详见 `OFF_WEAK_CACHE_AUDIT_20261113.md`，固定p0图及逐帧证据在 `offline_off_audit_20261113`；未新增前向或训练。

2026-11-13 用户授权同32压力pair双向B/D事件窗替换，两臂冻结checkpoint与阈值且全部保持去L3时序修正。线性谱事件q:q+4目标floor频率±2bin核心，左右各2bin渐变，四帧权重0.5/1/1/0.5，事件窗外输入严格不变，B/D对称；对替换区有效mask、真实状态、共享背景和已存原结果及查询概率核验，记录适配后两个通道、输入梯度边缘及输出事件窗外改变。D换入B是含正信号的反事实，不可称其响应为真实停发误填。新输出 `runs/motion_correspondence_20261104/event_swap_20261113`，A100 podID4 GPU3，脚本 `scripts/motion_event_swap.py`；成功终态complete/evidence，失败保留现场、不自动重试，DO_NOT_RELAUNCH: YES；无训练。

已启动替换干预 PID/PGID 102737，日志 `runs/motion_correspondence_20261104/event_swap_20261113.log`，等待一次终态。

双向替换终态完成，两臂32对原事件指标、查询概率、共享背景、mask及未变A/C/H0均通过核验。B换D局部概率对照82.81→82.39%、监督88.52→88.07%；D换B对照82.40→82.80%、监督88.11→88.43%，pair同时呈预期方向20/32、21/32。B弱命中对照52.34→52.34%、监督74.22→71.09%，D换B的D位置匹配是有正信号的反事实，不能叫误填。交换窗外适配两路严格不变、decoder窗外平均logit变化约0.00075–0.00079；同事件帧交换支持外适配raw/equalized仍有变化（归一化及补偿），边缘无sham，不可断言扰动无影响。单次小幅响应不足证明可靠区分或定位某模块；不自动扫窗口、改模型或训练。报告 `EVENT_SWAP_RESULTS_20261113.md`，数据 `event_swap_20261113/{evidence,summary,complete}.json`。

按用户要求只读审阅保留路径：A2实际memory/restore关闭、PlainUNetDecoder读取L5与L4/L3/L2/L1；累计stride为(1,1)/(2,1)/(4,2)/(8,4)/(16,8)，GroupNorm跨整个时频图统计，不能把卷积核等同完整感受野。单一后续提案是同pair双向互换L5 bottleneck而保持各自其余skip及去L3时序修正，检验L5对弱化/停发输出的条件因果敏感性，须控制离分布与全局变化；提案及停止规则在 `RETAINED_PATH_PROPOSAL_20261113.md`，尚未执行前向或训练。

2026-11-13 用户授权同pair双向L5互换：固定32压力pair及两臂checkpoint/config/验证冻结阈值，同一次编码的接收者L4/L3-drift/L2/L1 skip不变，仅交换完整L5；先核验重建事件及旧输出计数、固定查询概率、同次decoder基线与未更改A/C/H0，逐pair记录目标固定bin logits/匹配、L5相对距离及窗外均值/最大值与阈值翻转。全图特征互换或离训练分布，D←B为反事实不当自然误填FAR。node09 13:17失去GPFS成员、13:20重挂，当前14:44可访问但长期稳定未经证实，A100 GPU3空闲；运行 `scripts/motion_l5_swap.py <pressure_replay> <no_context> <l5_swap输出>`，独立输出 `runs/motion_correspondence_20261104/l5_swap_20261113`，终态complete/evidence，失败保留、不得自动重复，DO_NOT_RELAUNCH: YES，无训练。

L5干预已启动PID/PGID 120862，日志 `runs/motion_correspondence_20261104/l5_swap_20261113.log`，等待一次终态。

L5同pair双向互换完成：32对两臂的原事件/去L3修正基线计数及查询概率核验通过，同次decoder自重放和未互换A/C/H0逐位一致，模型/阈值不变。B←D/D←B固定bin logit均值变化对照约+0.000003/-0.000021、监督-0.000120/+0.000294，四个pair-bootstrap 95%区间均跨零；弱线与D反事实匹配对照各1对变化、监督无变化。B/D全图L5相对差中位约1.48%/1.11%，不能区分编码信息弱与decoder不敏感，也不能因小效应认定其他路径根因；窗外有小幅变化，未验证互换组合在训练分布内。报告 `L5_SWAP_RESULTS_20261113.md`、证据 `runs/motion_correspondence_20261104/l5_swap_20261113/{evidence,summary,complete}.json`；按预定停止，不新增前向或训练。

2026-11-13 用户授权固定两臂和32压力pair的L5表征探针：每pair一批次编码、核验原事件及去L3修正输出和C查询概率，只提取q//16、floor(f(q)/8)单个L5位置的512通道B/D特征；模型参数冻结、无梯度。离线预定pair差分线性ridge（标准化仅训练折、核/512、lambda=1、零截距），按预定replicate划4折（每折覆盖4 lag×两方向），4096次pair内标签随机交换和pair bootstrap，逐pair对照既有L5互换效应；探针拟合不更新检测模型。node09最近13:17 GPFS成员丢失、13:20重挂，当前可读但长期稳定未证实；A100 podID4 GPU3，脚本 `scripts/motion_l5_representation.py`，独立输出 `runs/motion_correspondence_20261104/l5_representation_20261113`，complete后离线执行 `scripts/motion_l5_probe.py`；失败保留、不自动重复，DO_NOT_RELAUNCH: YES，不训练检测模型。

L5特征提取已启动PID/PGID 122817，日志 `runs/motion_correspondence_20261104/l5_representation_20261113.log`，等待一次终态。

L5表征检查完成：两臂各32对原事件/去L3基线指标、C查询概率及同次decoder重放核验通过，检测模型无梯度/更新。预设4折pair分组局部L5差分ridge的留出排序对照15/32（46.88%，4096次pair标签置换单侧p=0.673），监督19/32（59.38%，p=0.234）；固定预测pair bootstrap区间分别28.13–65.63%及43.75–75.00%，不包括重拟合不确定性。上行对照3/16、监督6/16；下行12/16、13/16，仅探索性描述。已有整L5互换logit双向差区间均跨零；现有证据不足区分L5信息未保留与decoder未利用，不能证明非线性或其他位置不可分。按预设停止，不扫probe/位置、不追加前向训练；报告 `L5_REPRESENTATION_RESULTS_20261113.md`，证据 `runs/motion_correspondence_20261104/l5_representation_20261113/{records,l5_local_features.npz,probe_summary,complete}`。

按用户请求整理最近压力实验、干预、probe与讨论为 `RECENT_PROGRESS_20261113.md`，在 `evidence_20261113/` 导出小型预锁定清单、配对摘要、训练曲线及两臂末阶段实际配置；不把运行缓存、逐事件特征、数据或checkpoint纳入Git。不启动新任务。

2026-11-13 用户要求基于81d58ce现工作树分阶段复核并至多一个最小增量；HEAD=81d58ce、初始工作树干净，未新建工作树。A100 GPU3空闲，GPU1有其他项目任务不干扰；node09最近13:17 GPFS成员丢失13:20重挂，尚未证明长期稳定。容器 `/tmp` 为overlay、node09 `/var/lib/docker` 和 `/tmp` 所在本地ext4 `/dev/sda4`，而旧 `/tmp/exp_motion_resume_20261112` 是指向GPFS的符号链接，不能当本地scratch；若开展训练需先独立实测本地目录、恢复和校验回传。先按固定种子重建训练epoch0/13/26各100个dataset索引的监督元数据，统计各lag全线正对应、弱查询、非零/零缺失、强邻冲突与停发排除；这是实际epoch分布的样本而非完整训练序列或独立pair数。CPU脚本 `scripts/motion_training_supervision_coverage.py`，独立输出 `runs/motion_correspondence_20261104/training_supervision_coverage_20261113`，不运行模型，DO_NOT_RELAUNCH: YES。

监督覆盖首次重建误将epoch13固定SNR设为-26而实际课程为-28；已调用实际 `NewSimulationCurriculumCallback._stage` 修正，在 `runs/motion_correspondence_20261104/training_supervision_coverage_corrected_20261113` 对相同300索引复算并保留第一次产物，几何计数一致。额外按整个源四帧支持判定offset0是否缺失并统计独立pair：4/8/16/32秒弱查询 accepted 192/194/193/173个，其中offset0整块缺失0/0/1/7个查询、0/0/1/2个pair；弱查询与强邻冲突126/123/120/121个查询，停发混合块113/112/110/106个查询均未被当正对应。统计是300个训练索引抽样，pair可跨lag重复，不是完整训练或独立事件总体。

拟补的是既有validation缓存中的输入证据而非新模型前向：按缓存顺序预先固定前32对的B弱化/D真实停发，不根据预测选样。复用两臂同输入与冻结阈值，在CPU上只执行实际输入适配（raw-minmax与从原始谱生成的equalized），核对标签、边界、掩膜和原logits，按pair给出目标bin及±1Hz局部值；GT仅作离线坐标，局部峰不等于来源纯度。脚本 `scripts/motion_validation_local_evidence.py`，独立输出 `runs/motion_correspondence_20261104/validation_local_evidence_20261113`，DO_NOT_RELAUNCH: YES。

输入适配缓存分析完成，32对344有效事件帧、弱标签344/344为正且停发目标标签0/344为正。B-D局部峰pair均差：raw-minmax +0.00261（95% pair-bootstrap CI -0.00070至+0.00793），equalized +0.00669（+0.00311至+0.01058），B>D分别20/32和23/32；目标bin的两通道差区间均跨零。GT只提供离线坐标，峰值混有背景与其他分量；数值未证明活动判别可用。旧正式/压力测试已反复用于研发，不充当全新独立测试。

在相同32个预选validation pair及两臂上，允许一次定位“现有活动证据能否选择性控制修正”的推理反事实：严格逐batch复现保存logits、decoder自重放；不改变Q/K/V、lag、模型权重或阈值，直接以现有L1局部head的概率经4×2平均映射成 `[0,1]` 权重，decoder的L3从 `drift+correction` 变为 `drift+weight*correction`。L1本身有时序卷积和GroupNorm，不能称为纯当前帧证据；这不是训练模型或物理归属标签。评估配对B-D权重与弱线、停发、清晰、邻线和H0；若主要造成无区分压制或损害弱/清晰线且缺乏相应证据，不强行实现或训练。选择及规则先于结果记录；A100 GPU3，其他GPU任务不动，脚本 `scripts/motion_local_gate_counterfactual.py`；源与日志及中间输出位于容器本地非GPFS `/tmp/exp_lite_gate_20261113`，完成后校验回传独立runs目录，失败保留本地副本。DO_NOT_RELAUNCH: YES。

反事实PID/PGID 133423，顺利完成，320张整图重放逐位一致、decoder自身重放逐位一致，15.68 s；结果及原执行脚本从节点本地复制到 `runs/motion_correspondence_20261104/validation_local_gate_20261113` 并逐文件SHA256校验，原本地副本保留。B/D权重均约0.027、配对差区间跨零，A覆盖对照9.55%→1.10%、监督8.62%→0.82%，B弱召回9.38%→0%/7.42%→0%，C强邻保留34.18%→18.16%/35.94%→16.41%；停发仅1/32→0/32、0/32→0/32。按预设规则停止该固定函数候选，不将其改进为新模型、不启动训练或benchmark；不能据此否定所有可训练门控。仓库诊断脚本执行后仅将事件布尔mask改为显式复制，以避免原地修改缓存的临时metadata；实际执行快照保存在校验归档 `runner.py`，本次未重复前向。

训练与诊断母序列seed及noise seed两两不重叠，见 `runs/motion_correspondence_20261104/phase_review_complete_20261113/summary.json`；合成压力和既有测试已用于研发，不代表全新盲测。`phase_review_20261113` 首次离线汇总因容器旧版Matplotlib的 `set_yticks` 签名失败，已修正后在新目录完成，未重跑模型。完整口径、三组配对指标与单一下一步见 `PHASE_REVIEW_20261113.md`；小型证据导出 `evidence_20261113/phase_review_summary.json`、`local_gate_pairs.json`、`local_gate_validation.svg`。下一步仅建议先用实测或文献标定并冻结具备可分来源及弱化/停发的独立事件覆盖；不自动生成新数据、换方案或训练。
