# 面向弱动态线谱的跨时对应：阶段记录

## 身份与数据合同

- 2026-11-04；独立工作树 `/gpfs/home/huangxian/cds/exp_lite_motion_correspondence`，分支 `codex/line-motion-correspondence`，起点 `3b44d4092b2356489f911f7ec9a5e55e50b3ee16`。远程 `exp` 当时指向同一提交；原持久工作树干净，桌面旧树 `AGENTS.md` 原有修改未动。
- 旧产物位于 `/gpfs/home/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/`，只读复用。33轮运行冻结源码清单中 `src/`、`config/` 共267文件与起点逐项 SHA256 一致；其训练执行脚本另须以运行快照为准。权重、配置、阈值身份见旧运行 `paired_resume6_20261103_formal/{fixed,shared}/protocol.json` 和 `evaluation/threshold.json`。
- 原始输入为线性幅度谱；输入适配器对 raw 按样本／时间沿频率 min-max，equalized 独立由原谱 OTA 补偿，再拼接两通道。仿真为 2000 Hz 采样、1 s Hann 帧／步长、1 Hz 输入频格；L3 步长为 4 s × 2 Hz。原配置 `[1,2,4,8]` lag 对应未来 4/8/16/32 s，offset `[-3,3]` 对应 2 Hz 网格，边界掩膜排除无效候选。
- shared A2 用 pre-Drift 特征的 Q/K 正规化相关及共享正尺度产生实际 offset logits；V、lag 权重使用 post-Drift 特征，offset softmax 与 lag 权重读取 V，context 经过融合、时序块及 confidence 缩放残差进入 L3 skip。lag 权重由当前特征预测；并未直接比较源时刻质量。原损失 seg + 0.05 local；A2-S 的 null/signed lag/监督与 shared 无 null 路径并不等价。`corr_supervision.enable` 在 shared A2 不生效。
- 连续物理频差、`floor((f-origin)/2)` 的标签格差、采样特征格中心必须分别记录；软插值支撑和两条线同格均不证明物理可分。弱化非零是正活动，真实停发是负样本；unknown、boundary 和身份冲突不可强制分配。

## 文献与历史证据

- [Multiple DeepLofargram](https://doi.org/10.1121/10.0046669)：已读取用户提供 PDF 原文 pp.2612–2613。时域相位连续，工况过渡、相对运动、多种频率过程及缓慢幅值变化；仿真 512 Hz、256 s、1 s Hann、无重叠、1 Hz 网格；部分活动最短 20 s，白噪训练，海噪合成与 DeepShip 实测评估。SNR 定义为叠加前**总前景功率／背景功率**。20 s 是部分活动时长下限，并非弱化持续时间分布；OU 参数和速度范围仅为该文实验设定。其粗区域检测引导梯度恢复，并对恢复响应图施加时序结构约束；没有忽略线谱结构。
- [Accurate DeepLofargram](https://pubmed.ncbi.nlm.nih.gov/41411121/)：目前核验公开摘要，方法为波形扩散，讨论频率变化、噪声及出生／消失；文中数值与数据细节待可访问全文核实。
- [FLDNet](https://doi.org/10.1121/10.0034360)：目前核验公开摘要，编码器—解码器、注意力特征融合与连续性复合损失；具体仿真参数、SNR 口径待全文核实。不可将论文 dB 直接等同本仓库局部弱线 SNR。
- [DeepLofargram](https://arxiv.org/html/1912.00605)：原文使用随机游走频率、白噪声，时间域单线 SNR 定义为 $a^2/(2\sigma^2)$；500×256 频谱随机裁剪，标注密集线谱图。其尺度及单线设定不能直接规定多线近邻频移和短弱事件概率。
- 旧沿线／固定为独立训练对照，shared 是不同对应头的训练比较；A2-S 同时改变 null、双向 lag、监督；33轮是两臂各自恢复的预算比较；strict19 是同一 shared 权重的推理干预，不能混为同一种对照。旧 validation 已用于设计和诊断，不能再当独立最终测试。
- 既有 paired test C 弱事件几何按 pair 等权：4/8/16/32 s 平均绝对位移约 0.058/0.108/0.212/0.435 Hz；该口径为 motion 配置，勿与旧数据 0.047/0.093/0.184/0.353 混算。旧幅值弱化 1/2/4 s、C 邻线通常高侧且平行、H0 白噪。strict19 中 offset0 未改变逐对弱／双线命中；这只排除该冻结模型与样本的明显敏感性。

## 执行进度

- 资源检查：podID4 四张 A100 分别已被其他进程占用 4.8–5.3 GB，不能从瞬时零利用率推断空闲。遵照此前用户要求，不转用其他 GPU 启动长任务、不终止或迁移作业。允许的 CPU 两线程只读核对独立推进；训练尚未启动。
- CPU 核对计划：`scripts/motion_correspondence_data_audit.py <旧shared33运行> <新工作树runs/motion_correspondence_20261104/baseline_audit>`；复用 120 个 validation C 缓存全部线元数据，并按原启动日志的实际样本 ID 重新生成前 32 个训练 batch 中的 C 样本。训练是抽样而非全量普查。只读旧产物、零模型前向；不重算已存在的全量评估。
- 旧 validation 120 C pair 共 1,139 条线，弱段 1／2／4 秒分别 40／44／36 pair，起点四种时间格相位均有，邻线 120/120 高侧；弱帧有效源的 pair 平均绝对位移 4/8/16/32 s 为 .055/.106/.194/.382 Hz（各 lag 有效 pair 118/117/112/104）。原训练实际首32 batch 中 31 个 C 样本：1／2／4 秒分别 9／13／9、邻线 31/31 高侧；同口径位移 .063/.122/.227/.388 Hz，有效 pair 31/31/29/27。这是启动样本，不代表全轮分布。完整逐线数据见 `runs/motion_correspondence_20261104/baseline_audit/baseline_geometry.json`。
- opt-in `line_sim_v4_evidence` 假设：旧 1/2/4 与实验 8/16/32 秒各占选择集合；20% 场景尝试 2–4 Hz、32–96 s 平滑工况过渡，失败最多8次后记录；邻线预期高低侧各半，20% 尝试独立相对漂移，记录实际和失败；训练白噪，机制测试使用白／AR(1)有色／缓变合成背景。并非自然频率或实测概率；保留全部原配置。首4个旧 validation 输入／标签／mask与旧缓存逐位相同，配对、停发及旧默认测试通过。
- 已冻结新诊断候选：训练 epoch0 3,780 个场景、validation 120 对、test 360 对（1,800 个变体），新语义种子 4725101/4725102/4725103，检查训练27轮全部场景 seed 与两种评估无交集；三类背景分别 109/130/121 对。直接顺序取 360 对，不按位移或模型结果拒绝采样。见 `runs/motion_correspondence_20261104/diagnostic_v1/manifest.json`。下一步仅 CPU 两进程实际渲染并审核每对 A/B/C/D/H0，记录真实分层、拒绝／回退、标签与可视化；不占训练 GPU。
- 长任务记录：在 podID4、UID20240803、`CUDA_VISIBLE_DEVICES=`、每进程单线程，执行 `/opt/conda/bin/python scripts/motion_evidence_data.py audit runs/motion_correspondence_20261104/diagnostic_v1`，2 个 CPU worker；输出该目录 `audit.log`、`audit_launch.json`、`data_audit.json`、`data_examples.png`、`data_complete.json`。源码快照见目录 `source/`，基于 `3b44d40` 加新数据代码；**DO_NOT_RELAUNCH: YES**。
- 审核完成，pod `huangxian-4-5877c47f64-gttbr`，父 PID/PGID 180884，两个 CPU worker，不使用 GPU；360 对、1,800 变体均通过基础配对／标签／有限值检查，耗时119秒。弱段长度 1/2/4/8/16/32 秒为 68/58/63/46/63/62 对，四种起点相位为 82/101/89/88；邻线高／低为178/182，4对有交叉。过渡请求83、应用77、回退6；独立邻线请求／应用86/86。按目标弱段平均32秒位移：静态144、小位移128、较大50、源不可用38；全活动线几何严格可分69对，其中较大位移组8对（不代表该可分 lag 一定跨越1 Hz）。此为压力混合，不代表自然比例。
- 重要缺口：上述源“活动”尚未排除源时刻也弱，且首轮输出未保存逐线连续轨迹；仅复算每对 C 变体一次补齐紧凑轨迹与“四帧源全活动且非弱”的严格几何，不重渲染其余四种变体，不运行模型。命令 `python scripts/motion_evidence_geometry.py <diagnostic_v1>`；2 CPU worker，无 GPU；校验生成器与审计冻结源码相同。输出 `line_trajectories.jsonl.gz`、`source_geometry.json`，不覆盖首轮产物。**DO_NOT_RELAUNCH: YES**。
- 源有效性与逐线轨迹补查运行于 podID4，父 PID/PGID 181289、worker 181297/181300。
- 严格非弱源复查完成：原360对中66对、440个查询－lag可用；其中仅8对至少一个可用位移≥1 Hz。扩大**同一生成分布的种子池**至1440对，不调漂移，选择规则先写入 `evidence/plan.json`，只用元数据分层锁定360对。候选池中按原块中心口径可分的 ≥1／0.25–1／<0.25 Hz 分别32／83／153对，先取30／70／70，其余按索引补齐；不是自然比例。清单 `evidence/selected_pairs.tsv` 和种子可重建完整5变体，原256对的合同审核复用，新104对的520变体审核耗时33秒。最终集真实弱段长度 1/2/4/8/16/32 s 分别46/55/67/58/70/64对；高／低邻线186/174对；3对轨迹交叉；白／有色／非平稳背景106/131/123对。目标过渡请求87、实现82，回退5。`evidence/variant_audit_complete.json` 记录完整口径。
- 坐标复核：卷积 padding/stride 给 L3 标称锚点 (4q秒,2k Hz)，不等于之前筛选的块中心 (4q+2秒,2k+1 Hz)；感受野覆盖更大，锚点不证明某线特征归属。保留原先冻结事件清单，不按修正后模型结果调整。以实际锚点重查全活动线支撑和真实 valid mask，135/360对具有可分非弱源，1020个查询－lag（4/8/16/32秒分别124/204/306/386），其中24对含至少一次 ≥1 Hz 位移；C变体CPU重建耗时25.7秒。见 `evidence/anchor_summary.json`。这只是来源几何条件，不是模型正确读取的证明。
- 新增的 `OffsetPositiveLoss` 仅对实际读取 V 的 softmax 后 offset 概率施加正例软交叉熵；目标使用源连续频率相对最近查询卷积锚点的位置，而非简单频差除2或 floor 格差。两端全活动、合法且所有其他线支撑不重合才监督；弱而未停发可为正例，真实停发仍由原分割负监督处理，未知／碰撞／越界跳过。权重 0.002 是待验证的固定假设，默认关闭，没有新模型参数或推理 GT。仅凭几何标注不能证明 V 的信号归属。
- CPU 校验：原缓存前4样本输入、标签、mask 逐位一致；18项针对性测试通过，覆盖两方向／亚格／边界／短停发／冲突／空样本、默认关闭、同权重推理逐位一致，以及独立辅助损失到 Q/K 与共享尺度的真实非零有限梯度。关闭状态不改变模型结构参数；尚未完成 GPU 端到端测速和训练。单次4个C样本目标生成CPU约2.8秒，明显需优化，且该值不是完整训练步耗时。
- 再次检查 A100 四张均有他人进程、约4.8–5.3GB显存占用，故无可用空闲卡；未启动 benchmark、训练或模型评估。**结论不能声称监督有收益或无收益**。下一步先在保持样本和标签语义下解决目标生成瓶颈，并在 A100 空闲后完成同步计时、显存与数据顺序核验；再固定同一初始化、训练预算和阈值规则执行唯一配对训练。
