# 近邻弱线研究现状

截至 2026-11-20，分支为 `codex/line-motion-correspondence`，源码基点为 `e9c887b` 加工作树。0–4 条线、单频带双路四组已完成同批小试、训练、验证选点和一次独立盲测。像素软标签＋连线保留为弱帧检测基线。逐线 f＋Q 在谷中合并事件的接续表现值得保留研究，但其测试假线超过预算，真假偏峰挑战也缺共同有效读数。完整数字见[本轮执行结果](implement.md#随机-04-条线的四组盲测2026-11-20)。下表保留此前数据及双槽模型的历史证据。

## 已核验的进展

| 阶段 | 结果 | 可以得出的结论 |
| --- | --- | --- |
| v3 双槽 H/Q 匹配训练 | 两臂各 24 轮、1200 次优化更新，各用 9,600 个不重复母场景和 19,200 个视图。逐批摘要相同，选中检查点为各自 `best-06.pt` | 训练目标部分拟合。第 1 至 24 轮训练总损失 H 为 40.626→2.055，Q 为 40.619→2.241。冻结验证的中心和谱形损失也下降 |
| 冻结工作点与近邻覆盖 | 各验证轮均选阈值 1.0。在每母 0.25 条假线预算内，两臂的候选阈值均无弱帧命中或回升接对。验证近邻有效定位 8/173 帧，独立自然测试 2/167 帧。测试的 2 帧两臂均未检出 | 1.0 导致全弃判。门控前，现有两槽也常同时跟随邻线。H 与 Q 的检测差异缺乏有效证据 |
| 旧双槽冻结降噪反事实 | 原验证 32 母，固定轨迹、分量、源状态、检查点和阈值，仅将背景功率降低 6 dB。可定位帧 8→28，覆盖 7→13 母。母场景等权配对差 +10.94 个百分点，95% 区间 [5.21, 17.52] | 在降噪后可定位的 28 帧，两臂各有 19 帧的两个中心都更靠近邻线。背景可观测性改善后，模型归属仍是限制 |
| 单频带实现与波形预检 | 用 30–285 Hz 的 256 个原生频格，维持 256×256、1 秒 Hann 窗、1 秒步长。42 母与旧低频块逐元素一致，255 个重叠帧的幅度谱和标签一致。32 个申请近邻母中，v3 参考 SNR 为 −6.44 至 +5.68 dB，目标、背景均积分到同一 1 Hz 后为 −8.66 至 +3.46 dB | 单频带输入、波形配对及标签管线通过预检。后续同时记录同带信噪比和计入邻线泄漏的信干噪比 |
| 单频带近邻训练门槛 | 在逐帧实测间距为 `[1.5,3)` Hz、邻线的 1 Hz 功率确实更强的 185 帧、28 母内，原背景仅 4 帧、4 母可定位。对同一 32 个申请近邻母做背景 −6 dB 对照后，达到 52/185 帧、15 母 | 对照通过最少 24 帧且覆盖 8 母的门槛。原背景下的数据配方仍未通过 |
| 稠密读出容量 | A2 单频带前向得到有限的 `[1,1,256,256]` logits。人工 logits 能保留同帧 3、4 条线，包括同一阈上段中的两个局部峰。固定频谱打分下，无背景的两份实波形分别为 256/256、256/256 帧读齐，原背景均为 0/256，降噪后为 21/256、0/256 | 解码容量已验证。低信噪比检测收益仍待后续匹配实验验证 |

[训练及归档记录](implement.md) · [冻结损失、阈值与掩膜复核](frozen-audit.md) · [单频带规格及文献依据](single-band-design.md)

## 四组对照的数据依据

独立 32 母原背景有 41/197 个可定位弱帧、14 个成功母，27/30 个低谷事件合并且两端可归属，超过 24 帧/8 母与 8 事件/8 母门槛。旧配方的同口径基线为 4/185 帧、4 母和 20/28 个事件。原始实测统计收束。

最新入口采用单频带随机线数 0–4，已在 48 母完成预检。[数据入口](../../../../../scripts/single_band_recovery_recipe.py) 已接入四组训练、解码和评分。逐线模型每帧最多输出四个中心，按跌落前可归属的锚点匹配真实轨迹，空场景监督四个槽都关闭。推理只输入混合谱。

新根种子独立冻结训练、验证与盲测；已审阅的母键只作开发或预检。所有组共享原始幅度和 OTA 均衡双路，原始路保留跨帧幅度尺度，均衡路沿频率逐帧归一化。门控前弱线命中 C/V、命中被滤掉 (C−G)/C、门控后命中 G/V 与回升结局分别计数。定向可见层与自然组分别报告。

## 证据位置

### 单频带四组正式对照登记

数据、小试、四组训练、四组选点、测试和配对报告均退出 0。f＋H、f＋Q 控制器 PID/PGID 分别为 39583、39590。每臂 1200 步，四份训练序列 SHA256 完全一致。四个入选检查点均核验 SHA256，分别留在 node09 的原始运行目录和 DSS8440 的恢复目录。验收已结束，按本轮停止条件保留像素对照与 Q 的归属假设，未追加测试集调阈值或训练。[验证及测试摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-four-arms-20261120a/summary) · [训练数据、候选与入选检查点](/data/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/single-band-four-arms-20261120a)

准备终态 0（PID/PGID 37482）；同批 8 母四组冒烟终态 0。正式命令 `python -m scripts.single_band_four_arms train <run> --arm <arm>`。A100 卡 1 运行 pixel、f+h，卡 2 运行 f、f+q，独立单卡，阶段之间复核可用性。日志在 `logs/train-<arm>.log`，step-{300,600,900,1200}.pt 保存权重、优化器、AMP 状态与样本序列摘要；随后 run 内 select 写 best.json，全部锁定后 test 写四份 test.json。

同批 B=8 覆盖 0–4 条线、18 个 V 帧与 6 个 R 事件。四组均完成反向传播、优化器更新和解码，真轨迹控制正确区分无候选、门控清空、接对和换邻线。训练 576 母共 1019 个已冻结视图；验证及测试各 192 母，母键和文件摘要跨集无重复。pixel 控制器 PID/PGID 39148，f 为 39157。两卡首步损失有限。GPFS 的大文件写入报 EDQUOT，step-300 完整检查点已按 SHA256 核对，双份保存在 node09 与 DSS8440 的 `/data/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/single-band-four-arms-20261120a/recovery`。

机制诊断沿用上一轮等量级挑战的 82 母，中心频率在单频带有效区 53–262 Hz 的 51 母入选。仅取旧波形逐元素相同的低频块，锁定测试点后评估。单频带主对照使用全新合成盲测母；既有挑战另表，不用于选点。跨臂有效帧取交集，对母键配对重采样。实录原始身份未知，主表只解释仿真性能。

2026-11-20，node09 podID4，工作树 e9c887b 加当前实现。新输出根 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/single-band-four-arms-20261120a`。CPU 使用 `python -m scripts.single_band_formal_data <run>/data` 准备固定训练、验证、测试各 576/192/192 母，根块起点 26113001/26113101/26113201，各根 12 母。训练每母取原窗参照、一个适用干预（零线及被拒干预仅参照），验证与测试用原窗参照。四组相同步数和样本序列，AdamW、1e-4、seed 42、batch 8、每组 1200 **实际**更新，每 300 步验证。在每母 0.25 假线预算下，先最大化 G，再最大化接对数，再较少假线、较高阈值；跨检查点同分保留较早轮。四组测试工作点全部锁定后评分，配对差按母重采样。只有在共同有效分母上能计算增益时才谈机制，弃报保留在原分母。新训练限单卡独立进程，先验同批冒烟，终态使用状态、最佳点与测试 JSON 核验。DO_NOT_RELAUNCH: YES。

### 随机线数预检登记

执行入口为 `python -m scripts.audit_single_band_recovery_recipe variable-count <输出目录> --workers 3`。node09 CPU，项目解释器，基点 e9c887b 加当前工作树。根 26112311–314，48 母，其中 32 母含指定近邻对，原背景数据门槛沿用 24 帧/8 母及 8 事件/8 母。另 16 母为纯背景或孤立线。运行根 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/single-band-count-20261120a`；终态看 terminal.txt、data/summary.json、data/events.json 及聚焦测试日志。DO_NOT_RELAUNCH: YES。

终态：PID/PGID 37213，退出 0。核对 48 母标签，零线样本补齐空形状字段，最终 NPZ 位于同运行根 `ready/`。0/1/2/3/4 线各 8/8/12/12/8 母。近邻组 V/F 为 28/228，来自 13 母；R/E 为 29/31。三项聚焦测试通过。按线数的结果与 NPZ 校验见[汇总](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-count-20261120a/summary.json)和[归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-count-20261120a/archive.sha256)。本轮只验收数据，未启动训练。

### 本轮数据侧执行登记

2026-11-20，node09 / podID=4，CPU、项目解释器、3 workers，基点 e9c887b 加当前工作树。运行目录 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/weak-line-single-band-recipe-20261120a`，入口 `python -m scripts.audit_single_band_recovery_recipe {baseline,development,preflight} <阶段目录>`；baseline 加 `--old-dir` 指向上一轮单频带预检。按序复核旧 32 母、开发 26112101–104、冻结预检 26112111–114。每根 4/2/2 母申请可见／合并／自然。开发通过才打开独立批次。只对两分量调接收功率，逐键检查背景不变。终态产物为每阶段 summary.json、events.json、plan.json 和运行终态；未开始模型训练。DO_NOT_RELAUNCH: YES。

终态：a（PID/PGID 36401）写完旧数据事件表，汇总时旧 JSON 字段名不符退出 1。b（36619）从已有事件表和后补的按实际间距汇总文件逐母核对，开发及独立预检顺序完成，退出 0。b 的完整 NPZ 在同父目录的 `weak-line-single-band-recipe-20261120b/{development,preflight}`，每批 32 份。GPFS 保留[复现清单与摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/weak-line-single-band-recipe-20261120b/archive.sha256)，包括逐母逐帧索引、请求参数、源码、NPZ 摘要及测试。

所有路径均相对于 node09 ext4 上的 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence`。这些运行已经结束，`DO_NOT_RELAUNCH: YES`。

| 运行目录 | 关键文件 |
| --- | --- |
| `weak-line-recovery-online-v3-20261120` | `f+h/best-06.pt`、`f+q/best-06.pt`、`natural-test-pairs.json`、`challenge-pairs.json` |
| `weak-line-recovery-frozen-audit-20261120` | `audit.json`、`training-loss.png`、`two-valid-test-frames.png` |
| `weak-line-recovery-near-background-minus6db-20261120` | `summary.json`、逐母结果和配对示例图 |
| `weak-line-single-band-preflight-20261120` | `preflight-plan.json`、`data-audit.json`、`control-audit-by-realized-gap.json`、`readout-audit.json` |

本次整理核验了两份旧检查点可读及上述 JSON 的摘要。单频带源码先前受 GPFS 写入配额影响，工作树的三个新入口仍为符号链接，源码副本和可移植补丁的位置见 [执行记录](implement.md)。波形、模型检查点与实验产物保留在 node09。
