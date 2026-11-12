# 执行检查点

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
