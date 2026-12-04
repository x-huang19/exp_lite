# 逐线 query 任务检查点

## 第七轮 A 的端到端训练　26-12-04

用户确认本轮末步作为新版全量的开发验证结果，第七轮 A 为同预算对照。可从仓库直接回读结果、训练收据、源码及全部检查点摘要。[新版全量结果](../../../evidence/direct-line-query-full-20261204a/README.md)

按用户要求做一次完整训练。用第七轮 A 的共同初值、五项损失、32 槽、原冻结谱图及原始排程，seed 42、AdamW 1e−4、batch 8、8 轮／10,176 次成功更新。从原混合谱逐批重算特征，联合更新 A2 编码、轨迹相关、时序混合、解码、query、报告底层、报告残差及精修。A2 的分割与 ridge 辅助输出和稠密 f＋H 输出不进入 query 前向或这轮损失。它们不形成新的训练目标。逐母维持第七轮 A 的监督与分母。旧 A 仅供已完成的对照，初始化采用当时共同起点。

2026-12-04 11:13:56 上海时间在 podID4／node09 的空闲 A100 0 号卡启动，控制器 PID／PGID `2903120/2903120`，Torch `2.0.1+cu117`，UID/GID `20240803:20240803`。**DO_NOT_RELAUNCH: YES**。末步读取完整权重，复用已冻结验证及开关补集。门限用完整标注的 2,160 母、552,960 帧上的 ≤28,002 个误报点预算，匹配容差 ±0.75 Hz。逐键对比 A 的近邻弱线、双中、门前双中心、重复报点与回升身份。[持久运行登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/registration.txt) · [训练入口](../../../scripts/direct_line_query_full.py) · [评分入口](../../../scripts/direct_line_query_full_score.py)

15 项定向测试通过，训练进程 PID `2903136`。首步五项损失均有限，8 个模块组共 11,961,802 个可训练参数、377 个权重张量均有非零梯度并发生更新，无断图张量。首步 PyTorch 保留显存 8,824 MiB。[首步梯度与权重审计](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/first-step.json)

12:24 完成 8 轮和 10,176 次更新，81,408 次主视图、376 次附带关态，实际排程摘要与 A 相同。训练 4,212.7 秒，CUDA 峰值预留 12,244 MiB，AMP 溢出重试一次。8 个轮末检查点已发布，末步 SHA-256 `c7f9667072f7768ff15442d6b2c2ad4194fb8c487b7b5e2d0d95892ac2b7be65` 已独立回读。导出 4,640 个验证视图及 160 个开关视图。原控制器 12:26:54 停在评分身份检查，唯一不匹配字段是帧评分器源码 SHA。使用第七轮 A 的已锁定帧评分器 `f1ce2a30…` 从原预测恢复 CPU 评分。**DO_NOT_RELAUNCH: YES**。[训练收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/training.json) · [原终态](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/terminal-status.txt) · [评分恢复登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/score-recovery-registration.txt)

14:43:52 冻结评分及校验归档完成，恢复汇总 PID/PGID `2938006/2938006` 退出码 0。首个恢复进程 `2937654` 写出原版逐帧结果后，当前开关脚本因依赖原评分器没有的 `assign_reports` 退出。随后复用已有效的逐帧产物，配套加载第七轮的原开关评分器完成汇总。训练和导出各执行一次。合计六份验证 JSON 的归档校验均通过，汇总 SHA-256 `bc46fbf988548f7cd7bc9f53d8fb7c44b682b46193a736e7c7f9ade314363004`。[恢复终态](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/score-summary-status.txt) · [冻结汇总](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-full-20261204a/validation/comparison.json)

第七轮 A→联合训练末步，工作点 0.227810→0.557335，已知区误报 27,801→27,780，总体命中 233,067→234,791／235,004，已知区同源重复 9,378→44。合成近邻双中 82→84／84。实录注入门前双中心 124→140／140，门后双中 96→125／140（保住 86、失去 10、新增 39），弱线命中 102→127／140。孤立线命中 8,106→8,103／8,114，重复 7,039→0。601 个回升事件接对 276→523、错邻 28→0。开关补集仍有退化：实录整对成功 36→22／98、关弱残点 58→76／98；合成整对成功 14→4／83、关弱残点 67→79／83。以上属于冻结开发验证与原开关补集。

第七轮 A 与 FLDNet、MDL 的等训练预算对照已完成，沿用这里的冻结 A 读数。对照覆盖自然近邻主表和开关、拥挤、跨谷三项边界。[等预算对照终态](../archive/2026-11/11-25-near-weak-fair-baselines/CURRENT_STATE.md)

## 第九轮等预算远加对照　26-11-25

已冻结 A 的命中键、960 个替换位置和全部 64 个留出母。替换的自然近邻母按白噪／有色／非平稳背景分到 105／108／109 个，清楚近邻母分别为 196／221／221 个。原整数排程摘要与 A 相同，81,408 次主视图中恰有 7,680 次换入新谱，376 次附带关态沿用原关联。新生成的 1,920 张谱和旧训练、验证、开关、留出谱逐张核过摘要，种子及谱图均无交叉。盲测核对预留种子。每档 192 母，原始视图中同时至少五线可定位的帧数按 5–9 线为 17,131／33,976／43,279／46,460／46,448，分别覆盖 185／192／192／192／192 母。[替换计划](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/preparation/replacement-plan.json) · [数据验收](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/preparation/data-receipt.json) · [A 保护键](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/preparation/A-protected.json)

node09 本地运行根为 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-far960-20261125a`。16 个 CPU 进程完成生成与数据核验，控制器 PID／PGID 为 668663，分轮归档 PID／PGID 为 668664，缓存阶段 PID 为 668708，使用 podID4 当时空闲的 A100 0 号卡。新特征按原缓存行号替换，原库以只读方式复用。验收通过后进入唯一实验臂的同序 10,176 步训练，随后按原验证预算冻结末步门限，再评分留出挑战。控制器在空闲卡不足时可选有足够余量的共享 A100，单进程显存分配上限 20%。DO_NOT_RELAUNCH: YES。[运行登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/preparation/controller-registration.txt) · [执行顺序与停点](implement.md#第九轮等预算远加对照)

训练 PID 669088 在空闲 A100 1 号卡完成 10,176 步，退出码为 0。8 个原特征行和初值输出逐值回读通过，新旧视图及附带关态混合批的串行和预取数据逐值相同，五项损失与梯度均有效。实际整数排程摘要 `384d65e480ca6d271e6cbffce4b905f9e3468c7cfa624d50210fae799a88d083` 与 A 一致，实际内容摘要 `6a8cbec6fe66ace3e4b5d50c05294dc944004d19b00b53eca5b9173cfa337034` 与换入清单一致。训练更新耗时 451.9 秒，吞吐 181.0 视图／秒，取数等待 9.38 秒，CUDA 峰值预留显存 3,606 MiB，AMP 重试 1 次。8 个轮末检查点均已回读校验，首末轮五项训练损失之和为 2.055→1.827。[有效训练清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/input-manifests/effective-training-manifest.json) · [缓存与预热](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/validation/preflight.json) · [训练曲线](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/validation/training.json) · [末步归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/step-10176/SHA256SUMS)

### 第九轮末步验收

原验证工作点用 2,160 个完整标注母的 552,960 帧，以 SHA256 相同的第七轮计分器选定阈值。A 与换数据臂的阈值为 0.2278100550 和 0.4358977377，误报点分别为 27,801 和 27,816，均在 28,002 点预算内。总体真点为 233,067→233,103／235,004。逐键保护结果如下。

| 原验证组 | A 命中 | 换数据臂命中 | 保住 | 失去 | 新增 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 合成近邻弱线，84 帧 | 82 | 81 | 81 | 1 | 0 |
| 实录背景注入弱线，140 帧 | 102 | 47 | 43 | 59 | 4 |
| 同 140 帧的实录注入双中 | 96 | 19 | 17 | 79 | 2 |
| 孤立线，8,114 帧 | 8,106 | 8,106 | 8,106 | 0 | 0 |

孤立线重复点为 7,039→6。实录注入门前双中心仅从 124 降至 120 帧，79 个丢失的双中帧里有 78 个在门前仍可同时匹配两个中心。59 个丢失的实录弱线命中里有 58 个在门前仍可匹配弱线。失守主要发生在报告阶段。601 个回升事件中，正确回接为 276→106，丢失为 99→299。[冻结门限、保护差集与回升](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/validation/validation-summary.json) · [失守帧的门前后核对](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/diagnostics/validation-stage-audit.json)

在 5–9 线远加留出组的 38 个共同可判帧、18 个母场景上，门前双中心为 27→33，追回 7 帧、失去 1 帧，母场景配对变化为 +15.8 个百分点，95% 区间 [0.0, 29.7]。门后双中为 22→30，追回 11 帧、失去 3 帧，变化为 +21.1 个百分点，区间 [−2.9, 43.5]。弱线命中为 27→31，关弱残点为 14→20，开关全对为 7→6。

远加开弱全 12,288 帧中，同源重复为 46,581→18,184，下降 61.0%。每千帧重复点减少 2,311.0，95% 配对区间 [1,925.8, 2,722.1]。其他已知区误报点为 2,308→618。9,341 个至少五条可定位的帧里，全检出由 1,436→1,319。原两线门后双中保持 38/38，近移由 17→15/38。10–17 线压力组远加门前双中心为 9→11，门后双中由 9→7，共同可判仅 12 帧、7 母。[全部 64 个留出母的评分和置信区间](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/validation/challenge-result.json)

第九轮结论为保留 A。远加训练改善了留出远加的候选覆盖并减少了重复报点。原任务的合成弱帧和实录注入保护未通过，失守以门后报告为主。进一步分析应区分实录对合成的报告分布及逐源排序变化。数据、冻结特征和原始预测留在 node09。首次末步归档的 PID 后缀定位有误，修复拷贝清单后从已完成产物继续发布。全部 12 组 GPFS 校验通过，训练及各评分阶段退出码均为 0。[末步归档与修复记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/validation/SHA256SUMS)

## 多线同母对照　26-11-25

本轮先验收新数据，再回放四个冻结工作点。固定 64 个合成母种子 26137000–26137063，其中 48 母为 5–9 条，16 母为 10–17 条压力组。每母生成原两线、远处加线、同数移近一条伴线三组，每组含弱线开启和弱线物理关断。共用背景、核心、裁切及未移动伴线。新增数据仍用 30–285 Hz、256×256、1 秒/1 Hz。共同可判开关至少 24 帧、8 母才比较，另要求三组共有的谷前和谷后锚各至少两帧。正式验证及盲测的谱图和阈值保持冻结。已有 DeepShip 录音清单与元数据中，没有同时避开原角色的录音、遭遇、船名和日期的备用长录音。Shipsear 训练目录有 7 条足长片段，缺少独立航次证明，暂未纳入。

新渲染为清洁混合谱和带背景谱寻找两侧半功率分开的峰。可定位峰须在对应物理中心 ±0.75 Hz 内，峰高至少超过两侧局部底噪 10 dB，单个注入分量的独立功率超过其余注入分量之和且达到局部底噪。共峰里未决分量保留物理活动与未知区，已分开的第三条线仍可制标。开关评分匹配所有已知活动可定位源，再查弱线带内的余点。两源兼容与实录未知掩膜已通过 7 个检查。[生成与验收](../../../scripts/single_band_crowding.py) · [四法回放](../../../scripts/single_band_crowding_replay.py)

### 数据与回放验收

| 合成组 | 母数 | 弱线物理关断帧 | 两线／远加／近移可判开关帧 | 三组共同可判 |
| --- | ---: | ---: | ---: | ---: |
| 5–9 线 | 48 | 254 | 66／66／40 | 38 帧、18 母，通过 |
| 10–17 线压力 | 16 | 97 | 22／22／12 | 12 帧、7 母，仅描述 |

两线与远加在全部 64 母的可判帧键逐一相同。主组近移使可判率降低 10.2 个百分点，按母重采样的 95% 区间为 [−14.9, −5.9]。主组实际弱线 1 Hz SNR 为 −6.56 至 8.98 dB，强弱功率差为 1.01 至 11.90 dB。三版本内背景和弱线逐母相同，实测弱线 SNR 差为 0 dB。第三线到弱线的中位间距从 23.61 移到 2.32 Hz。压力组实际出现过 17 条同时可定位。两档近移距离再拆分时共同帧分别为 15 帧、7 母和 23 帧、11 母，均按稀疏证据处理。[冻结配方](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/plan.json) · [分量与逐帧统计](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/audit-summary.json) · [母种子与录音核验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/isolation.json) · [全幅配对样例](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/paired-scene.png)

### 主组 38 个共同可判帧

每格依次为原两线、远加伴线、同数移近。以 ±0.75 Hz 一对一匹配全部当帧可定位源。弱残点在匹配留存源之后判定。

| 冻结方法 | 弱线命中 | 门前双中心 | 门后双中 | 关弱残点 | 开关全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLDNet | 38／36／29 | 38／37／31 | 38／35／28 | 13／10／9 | 25／25／19 |
| 稠密 f＋H | 38／38／38 | 38／38／38 | 38／38／37 | 35／34／11 | 3／4／26 |
| 第七轮 A | 38／27／22 | 38／27／23 | 38／22／17 | 28／14／3 | 10／7／9 |
| 第八轮 | 38／29／21 | 38／30／22 | 38／26／18 | 27／17／9 | 11／6／4 |

远加后 A 的双中变化为 −42.1 个百分点，95% 区间 [−65.7, −17.4]。16 个失配帧里 11 个在门前已缺双中心，另外 5 个在门后失配。11 个门前失配帧中，105 个未用槽落在已匹配伴线的 ±0.75 Hz 内。第八轮远加后也有 8 个门前失配。近移相对远加使 A 的双中再降 13.2 个百分点，区间 [−31.3, 2.3]，仍需更多同类证据把模型效应量估准。FLDNet 同一近移差为 −18.4 个百分点，区间 [−36.1, −4.0]。稠密 f＋H 门前为全频格候选，门前双中心仅说明其输出网格含有可匹配的候选。

主组每个开启版本有 12,288 帧。A 的已知区误报点为 832／48,889／46,098，其中同线重复 494／46,581／43,965。第八轮远加仍有 42,256 个重复点。远加时同帧至少五条可定位的 9,341 帧中，A 全检出 1,436 帧，第八轮 1,442 帧，FLDNet 6,353 帧，稠密 f＋H 9,176 帧。[四法逐键结果与全部配对区间](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/evaluation.json)

按本任务停点，此轮先把缺口定位在**全带伴线增加时的候选覆盖和槽位集中**。远处加线同时改变了混合谱的峰数与全带能量分布。近移另外显著降低了可判帧覆盖。下一次数据对照优先在等预算下换入制标通过的 5–9 线远处伴线样本，检验门前双中心和重复点，保留正式 A 及原主表约束。高密压力和实录的模型效应仍待独立数据支持。

### 运行和归档

执行根为 node09 的 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a`。8 个 CPU 进程生成 384 个视图，总耗时约 84 秒，四法回放使用一张空闲 A100，约 143 秒，PyTorch 峰值预留显存 1,240 MiB。两种 query 在 8 个冻结验证样本的原频率、分数逐值回读通过，两基线在存量实录样例的门后点位逐值一致。两个作业退出码均为 0。数据和逐母候选留在 node09 本地 ext4，清单、评分、源码摘要和图已校验归档。DO_NOT_RELAUNCH: YES。[复现与执行登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/README.md) · [四个原工作点与回读](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/replay-lock.json) · [终态](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/terminal.json) · [归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-joint-crowding-20261125a/SHA256SUMS)

## 实录背景本身有峰时的监督　26-11-25

已为全部 2,400 个 DeepShip 实录训练母、2,480 个实录验证母和独立开关验证的 64 个实录母生成附加标签。逐个核对原 PCM 块摘要、视图摘要和裁剪时间。480 张训练零注入谱、32 张验证零注入谱均与从原录音重建的输入逐格相同。训练与验证的录音、遭遇及 PCM 块不交叉。开关验证和自然验证来自同一验证录音池。运行使用 node09 CPU 四进程。[数据收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/data/summary.json) · [来源与重建命令](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/registration.txt)

对注入前的同一秒录音使用模型输入的 Hann 窗及 1 Hz 频格。沿用邻侧 4–8 Hz 噪声底和 10 dB 峰判据，以该峰的半功率带与注入中心 ±0.75 Hz 的计分区间是否相交，标出可能混淆的位置。前后各一秒也有相邻峰的情况另有标记。单秒亮峰也可能来自噪声。物理开关、连续轨迹和单分量谱形照常保留。只有被挡住的源帧撤去中心与归属监督，背景其他位置继续按未知处理。关弱对照对开关两张图、强弱两个位置共同核查，并复核共同的谷前锚。[制标实现](../../../src/data/preprocess/native_background.py) · [逐母生成](../../../scripts/build_native_background_labels.py)

| 实录背景分母 | 原可计数 | 本版仍可计数 |
| --- | ---: | ---: |
| 训练原始 reference 注入中心（每母计一次） | 556,362 | 484,620 |
| 全部 4,137 个训练视图的中心（含配对视图） | 1,059,287 | 922,895 |
| 训练关弱留强对 | 63 帧对 / 23 母 | 48 帧对 / 22 母 |
| 自然近邻弱线，可单独考核弱中心 | 140 帧 / 102 母 | 78 帧 / 62 母 |
| 同一自然组，可考核强弱双中心 | 140 帧 / 102 母 | 68 帧 / 55 母 |
| 独立开关验证，可考核整对 | 98 帧对 / 39 母 | 84 帧对 / 38 母 |

140 帧中有 72 帧至少一条注入线与背景峰带相交，其中 13 帧的重叠峰还得到前后两秒支持。被遮挡时仍知道注入分量物理上开或关。复用原候选和原阈值，第七轮 A 的关弱残点从原分母的 58/98 变为可判分母的 51/84，第八轮为 60/98 和 52/84。两次的分母变化只用于判断归属风险。多数残点仍出现在通过当前背景审计的帧。[缓存与逐项评分回读](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/readback.json) · [同背景开关实例](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/native-switch-case.png)

后续数据消费以 [data 目录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/data) 为附加标签根。原始训练文件用 `DirectViews(..., native_labels=目录)`，冻结特征缓存用 `training_data(args, native_labels=目录)`。自然验证用 `NativeLabels(目录, "validation", 原清单摘要)` 传入帧评分器的 `native_labels` 参数，开关评分用 `switch_inputs(root, native_labels=目录)`。

新训练数据在 `scripts.single_band_scale_train_data plan` 加 `--native-aware`，`run` 自动沿用计划中的标签版本。单个新母可用 `render_condition(..., native_aware=True)`。四线训练母 `26120357_03` 的开、关两张谱各自按新生成器重建，18 个字段与旧原谱加附加标签的读数逐项一致。合成空场景有完整真值，实录零注入只说明没有额外注入。后续统计分别给出可归属、重叠、持续峰重叠的覆盖率，保留原采样频位与难例。[生成器回读](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/renderer-check.json) · [产物校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/native-background-labels-20261125a/SHA256SUMS)

## 补充审阅　实测拥挤度与仿真线数

已核对频率位置。8,480 个非空训练母的核心基准中心全部不同，6,944 条附加线在各自片内全部恒频。下一版数据优先补核心带边、局部第三线和相对运动。对应的种子、实际轨迹与配对约束见[位置分析](design.md#频率位置随种子的变化)。

第八轮已完成，正式对照保留 A。本次只用 CPU 清点原训练、验证母及大连五段原声。9,936/10,176 个训练母为 0–4 线，全训练同帧至少五条可定位的只有 0.72%。在同一 4 秒持续峰口径下，大连 241/847 窗超过 9 峰（28.5%），现有九线纯仿真为 63/2,976 窗（2.1%）。大连 1 秒可见持续峰的 95 分位为 4，4 秒对应 17。长窗用于定仿真难度，1 秒混合观测决定是否给中心正例。[标签和短窗清点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/line-count-coverage-20261124a/counts.json) · [大连长窗](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/line-count-coverage-20261124a/long-windows.json) · [同口径九线仿真](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/line-count-coverage-20261124a/long-window-simulation.json)

建议保留低线数控制，补 5–9 线局部拥挤及少量 10–17 线挑战，沿用 32 槽。新增伴线进入核心附近前须处理三源共同制标与关弱评分。下一步用同一母场景的稀疏、远处加线、同数近移区分全带线数和局部拥挤的影响。有双中心仍漏报、关弱仍报残点继续作为监督缺口。[研究问题](prd.md#第八轮后的缺口与下一步问题) · [设计依据](design.md#线数与近邻拥挤度) · [最小对照与停点](implement.md#多线场景的最小对照)

## 第八轮冻结结果　保留 A

从与第七轮 A 相同的初值训练一臂，只改变报告可辨、未知和已知负例的制标。样本序列摘要 `384d65e4…d083` 一致，81,408 次主视图、376 次附带关态，完成 10,176 次更新。单 A100 训练 481.1 秒，CUDA 峰值保留 3,510 MiB，训练、导出、评分、训练集回放均以 0 退出。8 份轮末权重已核验，末步 SHA-256 为 `3ca256eb06dc5da477ad41f3d1b0791191b0bb0ad5eb1e4de240677135534d98`。[训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/aligned/training.json) · [正式输出](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/comparison.json) · [归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/SHA256SUMS)

| 冻结验证 | 第七轮 A | 对齐报告标签 |
| --- | ---: | ---: |
| 报告门限，严格大于 | 0.22781006 | 0.21496488 |
| 完整标注命中 / 235,004 | 233,067 | 232,753 |
| 已知误报点 / 上限 28,002 | 27,801 | 27,863 |
| 孤立线命中（分母 8,114）/ 重复点 | 8,106 / 7,039 | 8,107 / 1 |
| 合成近邻弱线 / 84 | 82 | 82 |
| 实录背景注入，门前双中心 / 140 | 124 | 119 |
| 实录背景注入，弱线 / 双中，分母均 140 | 102 / 96 | 99 / 92 |
| 两源活跃且均无可计分中心的 406,747 帧，未知带外误报 | 15,390 | 18,870 |
| 可判双线同帧双中 / 113,445 | 111,528 | 111,208 |
| 601 个回升事件，接对 / 错邻 / 丢失 / 弃判 | 276 / 28 / 99 / 198 | 286 / 27 / 103 / 185 |

原孤立线命中 8,106 个、合成弱帧 82 个均逐个保住。原 96 个实录双中保住 79、失守 17、新增 13。失守中 3 帧缺合格双中心，14 帧仍有合格双中心。按失守线区分，12 帧漏弱、5 帧漏强。两源都活跃但无可计分中心的帧里，未知带外误报按离最近物理中心的距离分解，≤0.75 Hz 从 3,597 降至 1,989，>0.75 Hz 从 11,793 升至 16,881。该分解使用已存输出和原工作点。[逐键变化与停点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/comparison.json) · [误报与漏报定位](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/error-localization.json)

配对开关按“开态双中 / 关态弱带多报 / 关态强线漏检 / 整对成功”计。实录 98 对从 92 / 58 / 2 / 36 变为 84 / 60 / 4 / 28，合成 83 对从 81 / 67 / 0 / 14 变为 79 / 63 / 0 / 16。每臂都沿用主验证冻结的门限。[配对结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/comparison.json)

训练逐点损失首末轮 0.420→0.373，恰一项 0.549→0.440。在原 56 个训练母场景的 82 个困难帧上，两臂都双中 60 帧。按同一谷前负责槽归属回放，两槽各自报对从 15 增至 24。改标学到了单线去重，对实录近邻与共峰误报的两项保护仍未过，按预登记保留 A。后续优先处理有合格双中心仍漏报与已知错误位置的报告分排序。[训练回放](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/training-readout.json) · [A 同批回放](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-owner-fit-audit-20261124a/summary.json)

### 四种方法的仿真与大连实录对照

补充冻结横向对照已完成。第八轮比单频带 FLDNet 多命中 7,429 个总体真点，纯仿真近邻弱帧为 82/84 对 42/84，实录注入为 99/140 对 67/140。相对第七轮 A，总体少 314 个真点，少 7,162 个重复点，其中 7,038 个来自孤立线。五段大连原始录音中，既有目录有 206 个事件完整落在模型频带内。3,088 个事件帧里，FLDNet、稠密 f＋H、A、第八轮分别有 121、600、421、564 帧同时吻合两条长窗参考峰。1 秒输入也支持双峰的 171 帧中分别为 31、68、26、43。原声只计参考吻合。正式验收继续保留 A。[四方法对照](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-four-method-comparison-20261124a/四方法冻结对照.md) · [八例图册](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-four-method-comparison-20261124a/figures/four-methods.pdf)

### 第八轮运行登记

接续控制器 PID／PGID `571719/571719`，训练进程 `571729`，22:33:31 取得登记的 A100。可用 [PID 收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/controller.pid) 和 [阶段记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/events.tsv) 对照。

2026-11-24T22:33:28+08:00 首次前置小批没有包含新增负例，`fit.exit=1`，尚未进入优化器更新。保留原日志。使用相同初始中心缓存选取一张确有新旧制标差异的训练视图，视图仅用于预检。用户已明确授权本轮共享一张 A100。接续在独立 `attempt-2` 下只用 node09 卡 0，GPU 剩余至少 28 GiB，进程显存限制约 10 GiB，卡在登记时为空。**DO_NOT_RELAUNCH: YES**。[接续命令和源码](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/attempt-2/registration.txt)

控制器 PID／PGID `570067/570067`，检查点归档子进程 `570072`，上海时间 22:24:54 启动。实际分配的设备与各阶段时间写入 [events.tsv](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/events.tsv)。

按 10,176 个独立训练母场景的原始视图逐源去重，有 696,733 个源帧获原轨迹可辨资格、缺普通外报标签，另有 6,198 个源帧获外报资格、缺原轨迹可辨资格。234 个经配对审计的关弱帧都能在对应混合谱上看到强峰，普通双峰标签却全部屏蔽了强源，本轮采用该配对见证保留强源监督。[训练覆盖](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/training-support.json)

已接手观测可报监督。第七轮 A 为冻结对照，新臂复用其初值和训练预算。[本轮口径及停止条件](prd.md#第八轮外报中心按观测制标) · [执行计划](implement.md#第八轮执行计划)

2026-11-24T22:24:41+08:00 已登记 node09 单 A100 作业，7 个定向 CPU 用例通过。源码清单摘要 `6a37bc80…43e6`。输入留在 node09 的只读工作盘，初查四卡占用、hx4 的 NVML 无法初始化，node06 无相同输入。控制器按空卡顺序启动；训练种子 42、8 轮、10,176 步。**DO_NOT_RELAUNCH: YES**。[命令、环境和终态文件](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-observability-20261124a/registration.txt)

## 第七轮执行登记（已完成，负责槽监督验收未通过）

第六轮已按原停点完成。两组共享局部混合谱，按源监督减少了重复报告。在实录背景注入的 140 帧中有 31 帧双中，仍有 89 帧两个中心都在却未同时报出。训练侧自然组 82 个双可定位帧中仅 39 帧同时奖励了两个负责槽，来自 29 母。两组均用原 1 Hz 谱和可训练的 32 槽，沿线谱形辅助中心精修。唯一对照是 B 增加固定负责槽的弱段与回升监督。[训练核对](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-training-support-20261124a/summary.json) · [第六轮能力边界](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-boundaries-20261124a/ceilings.json)

第七轮已接通只精修一次的可训练中心、谷前配对及在线归属。A、B 共用中心、实例、三态、逐点和恰一损失，B 额外用同源竞争和偏离时拉回中心的监督。17 项 CPU 边界测试通过，覆盖零投影复现、真格位置梯度、同源竞争梯度、归属冲突、未知及采样边界。[验收与停点](prd.md#第七轮验收) · [前向与损失](design.md#第七轮设计) · [执行计划](implement.md#第七轮执行计划)

2026-11-24 上海时间 21:07 在 node09 登记并启动 CPU 锁定。锁定成功，实录注入参考可见弱帧 `140`、门前双中心 `120`、报点双中 `31`。控制器 PID／PGID `556912`，归档进程 PID／PGID `556913`，容器 UID 0。**DO_NOT_RELAUNCH: YES**。

- 本地运行根为 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-owner-20261124a`，挂载为 ext4。源码清单摘要 `54bba330…df74`，训练协议摘要 `dba9ee82…e263`。锁定第三轮整槽、第四轮底分、第六轮恰一残差及原骨干。
- 启动时 podID4 四张 A100 各有计算进程。hx4 的 NVML 报错，node06 的共享 A40 无 node09 冻结本地输入；第四轮的 A40 小批兼容性曾不能逐项复现 A100 的中心。控制器按 45 秒间隔等空闲 A100，单臂一张卡，直到通过零投影与真实小批梯度门槛才正式训练。A／B 保持 seed 42、batch 8、8 轮、10,176 步的共同协议。
- 等待期间，用真实训练的 8 个冻结仿真视图在 CPU 完成端到端梯度核对。小批包含合成和实录背景的开关视图、自然近邻、共峰、单线和空背景，两臂共同损失逐项相同，骨干与第四轮底分无梯度，精修投影和中心头均有梯度。每臂 530,311 个可训练参数，其中负责槽损失在 7 个偏离真中心和 51 个同源竞争的源帧贡献梯度。此前 CPU 构网试用的 `device` 参数在旧源码快照中不存在，诊断改用同配置显式 CPU 构网。此检查采用 FP32，A100 的 AMP 初始逐位复现仍是正式训练门槛。锁定与预检材料已经 GPFS 读回校验。[参照锁定](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/preparation/protection.json) · [实际小批证据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/preparation/cpu-real-input-check.json) · [准备归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/preparation/SHA256SUMS)

### 第七轮 GPU 复用与训练供数

用户授权复用现有 A100 后，共享的 0 号卡通过原中心、三态和初始分的逐位复现。8 视图前后向的 10 次中位耗时为 44.35 ms，峰值 CUDA 已分配显存 2,249 MiB、保留 2,456 MiB。随后其他计算释放资源。原控制器于上海时间 21:19 在 2 号卡启动正式准备，进程 `559285` 继续原取数与缓存写入。

21:22 登记供数优化接续。原控制器 `556912` 暂停在等待准备子进程处，准备进程持续运行。新控制器 PID／PGID `559908`，归档 PID／PGID `559909`。新控制器核对准备进程真实退出状态和完整收据后，再运行同批计时和 A/B 正式更新。后续源码快照摘要 `9b9d2e87…6bda`，原准备快照留档。**DO_NOT_RELAUNCH: YES**。

- 在同一批计划视图上比较串行、页锁内存异步预取、异步预取叠加 12 GiB 高频冻结特征缓存。实际冷热混合及附带关态小批逐位相同，保留未定位峰的 NaN 哨兵。原数值比较将同位 NaN 判为不等，正式计时前已改为比较字节，最终后续快照摘要 `69805c55…e750`。计时包含前向和反向且无优化器更新。两臂共用获选方案，各用一张余量充足的 A100。余量门槛为 28,000 MiB，训练进程的 PyTorch 分配器上限为 65%。有效 batch、物理输入、步数、顺序和划分沿用原协议。[逐位复现与预热归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/performance-preflight/SHA256SUMS)

原准备进程以 0 退出，17,932 个视图的共享骨干特征、双路输入和静态标签均校验。24 批的同批前反向短测在 2 号卡做两次反序计时，每种供数方式的中位吞吐分别为串行 111.35、双线程异步预取 118.31、预取加 12 GiB 缓存 113.38 视图/秒。所选预取较串行快 6.3%。缓存两次波动较大，实际训练使用纯预取。0、1 号卡于 21:37 并行训练。两臂各 10,176 步，实际样本顺序 `384d65e4…d083` 一致。A、B 的训练循环分别为 520.3、549.2 秒，157.2、148.9 视图/秒。取数等待分别 14.3、14.9 秒，约 2.7%。两臂 CUDA 保留显存均峰值 3,510 MiB，20 秒整卡采样分别约 4,073、4,075 MiB，平均 GPU 利用率 36.7%、40.7%。8 个轮次的 16 份检查点已校验。[吞吐与显存实测](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/performance/SHA256SUMS) · [末步检查点校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/step-10176/SHA256SUMS)

首末轮中心损失 A 为 0.5311→0.5278，B 为 0.5596→0.5535。B 的负责槽项为 0.6980→0.6101。B 实录自然组有 341 母贡献有效源级事件，其中 303 母贡献 6,990 个中心拉回源帧曝光，278 母贡献 11,567 个同源竞争源帧曝光。曝光计数按实际前向累计。两臂溢出重试分别为 2 次和 3 次，样本与成功更新计数保持一致。[A 训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/performance/training-A.json) · [B 训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/performance/training-B.json)

### 第七轮冻结验证与停点

| 冻结指标 | 第六轮恰一 | A 共用改动 | B 加负责槽 |
| --- | ---: | ---: | ---: |
| 冻结门限，严格大于才报告 | 0.38110080 | 0.22781006 | 0.99094498 |
| 完整标注命中 / 235,004 | 230,685 | 233,067 | 78,562 |
| 误报点 / 上限 28,002 | 27,973 | 27,801 | 27,999 |
| 全场景重复点 | 12,631 | 9,378 | 8 |
| 实录近邻门前双中心 / 140 | 120 | 124 | 126 |
| 实录近邻弱线命中 / 140 | 55 | 102 | 0 |
| 实录近邻强线命中 / 140 | 93 | 130 | 0 |
| 实录近邻双中 / 140 | 31 | 96 | 0 |
| 实录近邻双中贡献母／录音 | 24／16 | 72／20 | 0／0 |
| 合成近邻弱帧命中 / 84 | 73 | 82 | 19 |
| 合成孤立线命中 / 8,114 | 8,106 | 8,106 | 8,035 |
| 合成孤立线重复点 | 106 | 7,039 | 0 |
| 合成双线同帧命中 / 113,445 | 109,137 | 111,528 | 13,014 |
| 各自双中帧上的重复点 | 9,136 | 678 | 5 |
| 三方共同双中 12,781 帧上的重复点 | 317 | 27 | 5 |

相对第六轮，A 原实录双中保留／失守／新增为 29／2／67，B 为 0／31／0；B 相对 A 为 0／96／0。原合成弱帧相对第六轮在 A 为 73／0／9，在 B 为 17／56／2。第六轮、A、B 的实录弱帧命中为 55、102、0，统一验证历史 FLDNet 为 67/140，稠密 f＋H 为 134/140。稠密 f＋H 实录双中也是 134/140。[逐帧保留与失守](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/comparison.json) · [已冻结基线](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-fldnet-budget-switch-validation-20261123a/main-table.json)

| 同一开关验证补集 | 第六轮恰一 | A 共用改动 | B 加负责槽 |
| --- | ---: | ---: | ---: |
| 实录 / 98，开态双中 | 49 | 92 | 0 |
| 实录 / 98，关后弱带多报 | 19 | 58 | 0 |
| 实录 / 98，关态强线漏检 | 12 | 2 | 98 |
| 实录 / 98，整对成功 | 35 | 36 | 0 |
| 合成 / 83，开态双中 | 76 | 81 | 15 |
| 合成 / 83，关后弱带多报 | 42 | 67 | 14 |
| 合成 / 83，关态强线漏检 | 0 | 0 | 59 |
| 合成 / 83，整对成功 | 35 | 14 | 4 |

| 回升分母 | 组别 | 谷前选中槽 | 接对 | 错邻 | 丢失 | 弃判 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 全部 601 | 第六轮恰一 | 226 | 123 | 19 | 306 | 153 |
| 全部 601 | A | 467 | 276 | 28 | 99 | 198 |
| 全部 601 | B | 0 | 0 | 0 | 601 | 0 |
| 固定四锚 578 | 第六轮恰一 | 226 | 123 | 19 | 285 | 151 |
| 固定四锚 578 | A | 465 | 274 | 28 | 86 | 190 |
| 固定四锚 578 | B | 0 | 0 | 0 | 578 | 0 |

B 未通过实录双中和孤立线命中保护。门前双中心比 A 多 2 帧，最终实录近邻双中从 A 的 96/140 降到 0/140。关态多报减少伴随实录关态强线全漏。A 的共同改动在冻结工作点增加实录双中和回升接对，同时明显增加孤立线重复及关态多报。结果仅支持上述分项收益与代价。训练、冻结评价和新归档控制器均以 0 退出，全部产物及 16 份权重从 GPFS 正式位置读回校验。本轮按停点收口，独立测试保持封存。[冻结评价](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/comparison.json) · [全量归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/SHA256SUMS)

## 核心场景文档的审阅补充

用户已审阅强弱线近邻的物理解释，并指定补入[核心场景文档](../../../核心问题、场景与物理出发点.md)。在“物理原理与实测依据”补入 1 秒 Hann 窗的 1.44 Hz 半功率全宽、强线谱翼掩盖弱线的算例，以及大连船 2 在 211 秒处的同中心双窗对照。由此区分片段内的存在证据与当帧可报的中心。末段把早期 32 槽缺口注明为历史复核，用第六轮已完成的去重和近邻双中结果替换原待办。[窗长与实测数值](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/nearby-tones-physics-20261124a/values.json) · [冻结槽与报告核算](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-query-boundaries-20261124a/ceilings.json)

## 第六轮执行登记（已完成，合成去重验收通过）

本轮比较逐点监督与每条可辨分量恰好报一次的监督。两组冻结同一套 32 槽和中心，共用前后帧及中心两侧的混合谱形。[执行计划](implement.md#第六轮执行计划) · [标签与损失](design.md#第六轮设计) · [验收与停点](prd.md#第六轮验收)

第五轮同帧读出 SHA-256 为 `61734b860ca42e74a66ee3635486e7a367c2213ff98e97cb1eac6e661cc908b0`。在 113,445 个可判双线帧中，原 84,222 个双中帧有 **16,452 个重复点**，67,770 帧双中且无重复。双中帧的重复数等于落入两源容差并集的已报槽数减二，全场景重复数为 21,064。原保护名单有 70 个弱源键，实录目标命中 0/140。[第五轮原分收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/frame/readout.json) · [原名单与差集](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/comparison.json)

2026-11-24 上海时间 15:30 在 node09 启动单次逐点／恰一对照。实验以容器 UID 0 执行，四张 A100 启动前均无显存占用和计算进程。控制器 PID／PGID `518838`，归档进程 PID／PGID `518839`。**DO_NOT_RELAUNCH: YES**。

- 本地运行根为 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a`，存储挂载为 ext4。源码清单摘要 `d9057c6e…1053b`，共同训练协议摘要 `dba9ee82…e263`。CPU 边界测试 14 项通过。
- 两组复用第五轮中心、原特征和逐点掩膜，新增缓存只写入同一时刻的 17 格双路谱值及候选归属。训练和验证按预测中心取相邻三帧，边界重复端点。恰一项在每帧按有效源平均，再按有效帧、同母有效视图、有效母平均；已由逐点 BCE 监督的单候选组与关闭负例沿用原 BCE。保护名单与独立验证开关补集仅进入评分。

### 第六轮输入与训练

冻结参照头 `2207237e…b55fe`、70 个原弱线键和 84,222 个原双中键均按原分复算。零投影时两组逐位复现第五轮首批报告分，两组各有 7,489 个参数。17,932 个训练视图的中心、96 维槽特征、中心解码特征和逐点掩膜逐位复现原缓存。合成 6,506/7,776 母、实录背景 1,872/2,400 母具备新增源级监督，分别覆盖 948,869 和 277,433 个按母去重的帧。在不同视图中统计的可辨源帧里，容差内完全无候选为合成 153,449/4,952,770、实录 75,659/1,324,688。含归属冲突和错位掩膜时，无可用组的源帧分别为 1,184,472 和 329,548。234 个训练开关审核帧中，开态有 224 帧为两源分别入组，关态有 233 帧保有强源组。[保护名单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/protection.json) · [输入校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/input-receipt.json) · [监督覆盖](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/group-audit.json)

两组各完成 8 轮、10,176 步、81,408 次主视图和 376 次附带关态曝光，顺序摘要 `384d65e4…d083` 与第五轮一致。所有更新均有有效恰一项。A100 2 号卡训练循环 195.2 秒，约 419 共享视图/秒，取数与传输 99.0 秒，CUDA 保留显存峰值 394 MiB。首末轮逐点组 BCE 0.2803→0.2700，恰一组 BCE 0.4446→0.4643、源级损失 0.7809→0.5470。完整验证逐批复现第五轮冻结中心、三态、槽序与底分，开关补集复现原 B 中心和底分。五个阶段及归档均以 0 退出，验证记录与 16 个轮次检查点已从 GPFS 正式位置读回校验。[训练曲线与顺序](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/training.json) · [末步检查点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/step-10176/SHA256SUMS) · [验证归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/SHA256SUMS)

### 第六轮冻结验证与停点

| 冻结指标 | 第五轮同帧 | 第六轮逐点 | 第六轮恰一 |
| --- | ---: | ---: | ---: |
| 冻结门限，严格大于才报告 | 0.97644830 | 0.97189718 | 0.38110080 |
| 完整标注命中 / 235,004 | 205,763 | 215,050 | 230,685 |
| 误报点 / 上限 28,002 | 27,994 | 28,000 | 27,973 |
| 全场景重复点 | 21,064 | 22,977 | 12,631 |
| 双中帧 / 113,445 | 84,222 | 93,517 | 109,137 |
| 各自双中帧上的重复点 | 16,452 | 20,065 | 9,136 |
| 三方共同双中 78,717 帧上的重复点 | 15,434 | 15,807 | 4,465 |
| 原 84,222 个双中键保留／失守／新增 | 84,222／0／0 | 78,738／5,484／14,779 | 83,876／346／25,261 |
| 合成近邻弱帧命中 / 84 | 70 | 58 | 73 |
| 原 70 个弱线键保留／失守／新增 | 70／0／0 | 57／13／1 | 70／0／3 |
| 实录注入近邻弱帧命中 / 140 | 0 | 0 | 55 |
| 完整标注假轨迹 | 95 | 330 | 491 |

按预登记条件判定 **合成去重通过**。在共同双中帧上，恰一组比逐点少 11,342 个重复点，同时保住原 70/70，原双中保留和全部双中都高于逐点组。第五轮原双中仍失守 346 帧。实录注入恢复 55/140，覆盖 41 个母场景、18 份录音；实录原生未知背景继续排除在误报分母之外。[完整评分及逐键差集](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/comparison.json)

| 回升分母 | 组别 | 谷前选中槽 | 接对 | 错邻 | 丢失 | 弃判 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 全部 601 | 第五轮与逐点组各自 | 0 | 0 | 0 | 601 | 0 |
| 全部 601 | 恰一组 | 226 | 123 | 19 | 306 | 153 |
| 固定四锚 578 | 第五轮与逐点组各自 | 0 | 0 | 0 | 578 | 0 |
| 固定四锚 578 | 恰一组 | 226 | 123 | 19 | 285 | 151 |

独立开关验证补集沿用同一门限。实录注入的成功数由逐点组 0/98 升至恰一组 35/98，按录音成组重采样差 +35.71 个百分点，95% 区间 [+23.16，+50.52]。合成由 50/83 降至 35/83，按母重采样差 −18.07 个百分点，95% 区间 [−32.14，−4.35]，其中关闭后弱带多报由 22 增至 42 对。实录中三个必需分数胜过残点或关态弱带已空的原分排序从 84/98 降至 76/98。实录开关通过数提升是冻结工作点结果，直接排序仍有失守。按预设停点完成单次验证，独立测试保持封存。[开关与回升明细](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-exactly-one-20261124a/validation/comparison.json)

## 第五轮执行登记（已完成，去重验收未通过）

立项依据来自第四轮排序组的冻结报点。27,839 个虚警中有 21,090 个同源重复，其中 16,423 个出现在两条真线都已命中的帧。实录注入的冻结候选覆盖 121/140 个可见弱帧，最终命中 0/140。[评分与门限](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/ranking/result.json) · [冻结报点校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/ranking/readout.json)

2026-11-24 上海时间 12:40 登记并启动单次本槽／同帧对照。node09 原挂载为 ext4，可用约 7.4 TiB，容器 UID 0。启动时四张 A100 均无显存占用和计算进程。控制器依次锁原名单、预检及准备缓存、训练、导出、评分。控制器 PID／PGID `507395`，归档进程 PID／PGID `507396`。**DO_NOT_RELAUNCH: YES**。

- 本地运行根 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-context-20261124a`。登记为 `train-registration.txt`，工作源码清单摘要 `84c07b4c…c294b5`，沿用第四轮协议摘要 `dba9ee82…e263`。CPU 局部测试 11 项通过。工作数据和新增预测中心、局部谱特征保留在 node09，轮末权重与稳定记录校验后发布到 GPFS。
- 训练前核对三份名单、零残差分、冻结中心、插值与槽间读取范围；生成全部 17,932 个视图的新增输入时逐批核对原特征和掩膜。每组沿用 8 轮、10,176 步、81,408 主视图和 376 附带关态视图。两组各取末步并各做一次冻结验证。[执行计划](implement.md) · [两组唯一差别](design.md) · [验收与停止条件](prd.md)

### 第五轮训练与归档

锁定第四轮末步报告头 `d9476ed1…8bf5c76` 和 64、8,100、73,700 个原命中键。两组各有 4,225 个参数。首批零残差时中心、三态和原报告分逐位相同。扰动同帧另一槽后，所查槽的报告 logit 在本槽组不变，在同帧组变化 0.29004。其他帧和样本均保持相同。全量 17,932 个训练视图的原特征和掩膜逐位一致。[原命中名单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/protection.json) · [首批核对](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/initial-check.json) · [输入校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/input-receipt.json)

两组在 A100 2 号卡按相同顺序完成 10,176 步。实际样本顺序摘要 `384d65e4…d083` 与第四轮相同。训练循环耗时 143.7 秒，共享输入约 569 视图/秒，取数与传输耗时 81.6 秒，训练峰值 CUDA 保留显存 282 MiB。第 1 至第 8 轮平均 BCE 本槽组从 0.28942 降至 0.28378，同帧组从 0.28945 降至 0.28258。正式验证的 4,640 母逐批复现第四轮中心、槽序、三态和原分。五个阶段和归档均以 0 退出，16 份轮末检查点及验证归档均经目标侧校验。[训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/training.json) · [末步权重校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/step-10176/SHA256SUMS) · [验证归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/SHA256SUMS)

### 第五轮冻结验证

| 同预算指标 | 第四轮排序 | 本槽 | 同帧 |
| --- | ---: | ---: | ---: |
| 冻结门限，严格大于才报告 | 0.98221958 | 0.97977769 | 0.97644830 |
| 总体命中 / 235,004 | 195,218 | 208,072 | 205,763 |
| 误报点 / 上限 28,002 | 27,839 | 28,002 | 27,994 |
| 重复报点 | 21,090 | 22,956 | 21,064 |
| 合成近邻弱帧命中 / 84 | 64 | 69 | 70 |
| 合成孤立中心命中 / 8,114 | 8,100 | 8,100 | 8,100 |
| 合成同帧双线命中 / 113,445 | 73,700 | 86,540 | 84,222 |
| 实录注入近邻弱帧命中 / 140 | 0 | 0 | 0 |

| 原保护名单 | 本槽保留／失守／新增 | 同帧保留／失守／新增 |
| --- | ---: | ---: |
| 64 个合成近邻弱帧 | 62／2／7 | 64／0／6 |
| 8,100 个合成孤立中心 | 8,100／0／0 | 8,100／0／0 |
| 73,700 个合成双线帧 | 71,548／2,152／14,992 | 71,901／1,799／12,321 |

同帧组比本槽组少 1,892 个重复点，总体命中少 2,309 个。相对第四轮参考少 26 个重复点、增加 10,545 个真点，但原双线逐帧保护失守 1,799 帧。本槽组重复增加 1,866 个，并失守 2 个原近邻弱帧。两组均在误报预算内，均未通过三份原名单的联合验收，实录注入命中均为 0 帧、0 母、0 份录音。按任务书停在单次冻结验证，测试集保持封存。[完整对照与失守键](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-context-20261124a/validation/comparison.json)

## 第四轮执行登记

第四轮于 2026-11-24 完成训练、冻结评价与拟合复查。排序组在完整标注验证上提高了命中，实录注入仍为零报，开关验收未通过。

- 沿用 `codex/line-motion-correspondence`、HEAD `66f8e36`。锁定第三轮末步 B `99e42d21…7b363`。代码暴露原 96 维逐槽逐帧特征，并复用 B 的整段匹配和按视图平衡的逐点 BCE。两个报告头各有 97 个可训练参数，公共骨干、中心、存在和三态均冻结。排序臂只增加 `softplus(z_off-z_on)`，预检核对最高残点梯度、强线排除和空掩膜。
- 9 项 CPU 边界测试通过。冻结清单 SHA-256 `dba9ee823e53a083e8431478b4008b9481427907405a3f0924f843207d3ae263`，主流 `83b36b12…b4c9`。两臂各 81,408 次主视图和 376 次同步附带关态，附带视图归回 94 个原母。17,932 份不同视图只提取一次冻结特征与掩膜，按原顺序消费。该计算选择减少重复前向；特征、原分和数据在 node09 ext4。冻结验证仍逐批核对候选中心、槽号、原分和样本顺序。
- 初查和启动复查时 node09 四张 A100 均有计算进程。使用 hx4 空闲 A40 和已有同摘要输入做 8 视图小批兼容性检查，三态一致，中心、分数和报点均未逐项复现。最大报告分差 0.0006353，部分槽的峰格选择发生远频跳变。正式作业保留 node09 A100，A40 只执行这一批预检。此差异用于设备兼容性判定。[预检归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/preparation/SHA256SUMS)
- node09 本地运行根 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a`，容器 UID 0。控制器 PID/PGID `455952`，检查点发布 PID `456014`，交付 PID `456015`。控制器每隔 45 秒复查 A100，等候上限 4 小时，选择显存和计算进程均空闲的卡。登记、阶段选择及退出见 `train-registration.txt`、`stage-status`、`phases.tsv`。**DO_NOT_RELAUNCH: YES**。

2026-11-24 上海时间 00:16:41 在 A100 1 号卡开始准备，00:25:08 在 A100 2 号卡训练，00:27:51 在同卡导出，00:29:35 开始 CPU 评分。所有阶段和归档均以 0 退出。两臂各完成 10,176 次更新、81,408 次主视图和 376 次附带关态，共用实际顺序摘要 `384d65e4…d083`。更新循环耗时 96.95 秒。8 个轮末的两臂共 16 份检查点均从目标侧读回校验。首批 B 的中心、分数与冻结报点逐项一致。全量验证和补集导出也通过 B 中心、槽序及原分一致性检查。[运行与训练档案](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/training.json) · [末步双臂校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/step-10176/SHA256SUMS)

新排序诊断在第三轮 B 保存的独立补集原分上复核。合成 83 对中 82 对中心齐全、60 对三个必需分数严格胜过残点或关态弱带为空。实录 98 对的对应数为 97、86，与立项读数对齐。

固定增益由 71 个合成训练开关母和 23 个实录训练开关母的 reference 谱得到，组中位数分别为 55.19262695 和 0.04381438，乘数为 1,259.69196896。实录 63 个训练可判对同母比较，增益使必需中心齐全数从 60 降至 49，三分胜过残点或关态已空从 53 降至 42。在干预前后都存在对应候选的帧上，开强和关强最高分的配对差中位数为 +0.0962 和 +0.0916，开弱为 −0.1057。用 B 原门限两种尺度均为 0/63 成功。两臂的正式数据维持原尺度。[固定增益登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/gain-plan/gain-plan.json) · [逐对增益结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/gain.json)

### 第四轮拟合复查

实际训练支持排序的有 76/94 母、160/234 帧。合成 128 帧来自 60 母，实录 32 帧来自 16 母。附带关态仅在第 1、3、5、7 轮出现。含有效排序监督的更新数按轮为 74／0／75／0／74／0／72／0，占全部 10,176 步的 2.90%。末 200 步的排序项为零对应空掩膜。

| 固定训练回放 | B 起点 | 逐点末步 | 排序末步 |
|---|---:|---:|---:|
| 17,932 份缓存视图按 81,408 次主排程加权的 BCE | 0.29373 | 0.28968 | 0.29003 |
| 160 个有效帧按母平均的排序 softplus | 0.49289 | 0.46983 | 0.46306 |
| 开弱 logit 严格高过关态最强残点 / 160 | 107 | 126 | 130 |
| 其中合成 / 128 | 82 | 100 | 104 |
| 其中实录 / 32 | 25 | 26 | 26 |

复查复用 B 的特征、掩膜和检查点，验证所有缓存摘要。BCE 对每个视图分别平均已知正负例，有附带关态的母平均两视图。排序回放按原有效母聚合，8 个轮末全部保留，工作点和末步选模规则维持冻结。排序臂的软损失总体下降且有波动，第 7 轮轮末为 0.46114、131/160 正序，第 8 轮轮末为 0.46306、130/160。两臂均有有限的训练内拟合，排序监督的额外正序收益来自合成，训练实录仍有 6/32 帧未正序。[各轮复查与分组 BCE](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/fit-review/fitting-review.json)

### 第四轮同预算验收

| 固定验证指标 | B 起点 | 逐点 | 排序 |
|---|---:|---:|---:|
| 各臂冻结门限 | 0.9861514 | 0.9833430 | 0.9822196 |
| 完整标注总体命中 / 235,004 | 168,830 | 188,630 | 195,218 |
| 两源可判同帧双中 / 113,445 | 47,315 | 67,113 | 73,700 |
| 完整标注总体重复报点 | 22,482 | 21,249 | 21,090 |
| 完整标注总体误报点 / 上限 28,002 | 27,541 | 27,745 | 27,839 |
| 合成近邻弱线命中 / 84 | 53 | 63 | 64 |
| 实录近邻弱线命中 / 140 | 0 | 0 | 0 |
| 孤立线命中 / 8,114 | 8,100 | 8,100 | 8,100 |
| 孤立线重复报点 | 0 | 0 | 0 |
| 完整标注假轨迹 / 上限 540 | 58 | 40 | 47 |

两臂逐个保住 B 的 53 个合成近邻命中和 8,100 个孤立中心。排序相对逐点总体多命中 6,588 点、多双中 6,587 帧、少重复 159 点。A 臂、稠密 f＋H 和 FLDNet 的原共同口径成绩见本页第三轮主表及开关表，既有阈值保持冻结。

| 独立开关补集 | 方法 | 成功对 | 开时漏弱 | 关后弱带多报 | 开时失强 | 关时失强 |
|---|---|---:|---:|---:|---:|---:|
| 合成 83 对 | B | 26 | 23 | 23 | 18 | 7 |
| 合成 83 对 | 逐点 | 42 | 11 | 27 | 7 | 4 |
| 合成 83 对 | 排序 | 41 | 8 | 32 | 4 | 3 |
| 实录注入 98 对 | B、逐点、排序各自 | 0 | 98 | 0 | 98 | 98 |

排序相对逐点在合成新增成功 3 对、失守 4 对，按母重采样差 −1.20 个百分点，95% 区间 [−10.99, +7.58]。实录两臂均为 0/98，23 份录音上逐对差均为零。三中心齐全且按原分可分或关态已空的实录对两臂均为 87/98。两臂在原验证的 2,480 个实录母、634,880 帧均零报；全组最高报告分 0.97867 和 0.97935，均低于各自门限。两臂全组 601 件回升与固定四锚 578 件均全部丢失，接对、错邻、弃判均为零。

**停点。** 排序臂改善了部分完整标注检测结果，开关总成功和实录恢复条件未通过。固定增益也未恢复实录报点。第四轮以一次冻结评价收口，独立测试与大连原生录音未参与。原分及训练特征保存在 node09，检查点、评分摘要与只读复查均已归档校验。[逐母保护与开关结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/comparison.json) · [全部评分校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/SHA256SUMS) · [拟合复查校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/fit-review/SHA256SUMS)

## 第三轮 B 的只读复核（第四轮立项依据）

| 对第三轮 B 的问题 | 冻结读数给出的答案 |
| --- | --- |
| 1 Hz 输入需要多细的标签？ | 固定原已命中的帧及其对应槽，只改变频率读法。依次用最近整数 Hz、舍入到 0.1 Hz 和原连续输出读数。合成孤立线 8,100 帧的平均绝对误差依次为 **0.269／0.074／0.071 Hz**，合成近邻弱线 53 帧为 **0.239／0.109／0.102 Hz**。后者只有 4 帧误差 ≤0.01 Hz。实录注入零命中，该组无命中误差可报。 |
| 能否按槽号固定去重？ | 在 113,445 个两源可判合成帧中，取超过 B 门限且落在唯一真源 ±0.75 Hz 内的报点。槽 19 和 22（从零编号）在 2,688 帧报同一源，在另外 38,873 帧各报一源。在读入谱图前，32 个槽向量的 496 对静态余弦中位数约 0，最高 0.317。 |
| 可定位和最终报告能否互相代替？ | 实录近邻的 140 个弱帧中，121 帧有落入容差且三态判为可定位的槽，最终报出 0 帧。冻结补集 `26134073_24` 帧索引 143 中，同一弱带开时是真线，最高命中分 0.7866，关后残点得 0.7883。 |
| 低分与错序各占多少？ | 实录 98 对中，86 对具备开弱、开强、关强三个中心，且三者分数都超过关态弱带残点，或具备三中心且关态弱带已空。另有 11 对具备中心却无法同时保真、去残点，1 对缺必需中心。86 是逐对可分上限。原验证全部 634,880 个实录注入帧的最大报告分为 0.98024，冻结门限为 0.98615。 |

在补集有贡献的 41 个合成母和 39 个实录注入母上，先取各张 reference 谱的幅度中位数，再取组中位数，结果为 53.43 和 0.0301，相差约 1,775 倍。原始幅度路保留该尺度差。它对零报的因果作用仍待第四轮的固定增益诊断。上述定位误差、槽对计数、分数顺序及幅度统计均来自已有缓存，第四轮成绩栏留空。[原分身份及母序](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/readout.json) · [开关逐对记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/switch-b.json) · [原评分结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/result.json)

## 第三轮执行登记

- 分支 `codex/line-motion-correspondence`，HEAD `66f8e36`。B 基于同 seed 42 初始化的 32 槽骨架，复用冻结 f＋H 双路特征和既有整段一对一配对，新增 97 个逐帧报告头参数。中心以单源实测峰及可归属锚建立；观测峰与另一活动线容差重叠或同一峰有多个可归属对象时，屏蔽精确中心。报告 BCE 以固定槽和停止梯度的中心判正，确认的同源重复、可知错位、审核关断频带和合成已知背景为负，实录未知带与未决频带屏蔽。每母分别平均已知正、负例并等权相加。最终分直接进原统一评分器，三态仍单独保存。
- 训练锁 `b9cc9dbe4bd16079b527965056e60f1650f15af1fd4d23311dcdf43f1dc1a62d`。9,600＋576 母、原 81,408 项顺序 `83b36b12…b4c9`，验证 4,640 母与原冻结清单一致。核验独立补集 128 母的对照视图，181 个可判对来自 80 母。实际训练 94 母的 234 个审计帧开时强弱均保留中心，关时 234 个强中心保留、弱中心为零，两视图的弱线共同锚均保留。七项 CPU 测试和 A100 有限前后向通过，可训练参数 519,847，预检损失 8.4723。初次单测修正了夹具中张量共享及源轴容量，实际标签和数据始终使用原归档。[预检与冻结证据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/preparation/SHA256SUMS)
- 工作根为 node09 本地 ext4 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-switch-20261123a`。启动前有过一次四卡占用拦截，空闲后 A 参考评估于上海时间 21:19:21 启动，B 于 21:20:00 在 A100 2 号 `GPU-c8a1ef51-77e7-19e1-fd13-ed0891764f23` 启动。容器 UID 0，`/opt/conda/bin/python`，AdamW 1e-4、batch 8、4 workers、8 轮共 10,176 更新。控制器 PID/PGID `439766`，训练 PID `439999`，检查点归档 PID `440078`，交付 PID `440079`。首步损失 0.9601／1.1209／5.5219／1.2132。命令、源摘要、实际阶段设备和终态写入 `train-registration.txt`、`source.sha256` 与 `phases.tsv`。**DO_NOT_RELAUNCH: YES**。

| 独立开关补集，成功对 | FLDNet | 稠密 f＋H | A 32 槽 |
|---|---:|---:|---:|
| 合成 / 83 | 46 | 4 | 9 |
| 实录注入 / 98 | 73 | 7 | 35 |

A 用原冻结门限 `0.7325382828712463`。合成开时漏弱 40，对照关后弱带多报 5，开、关时强线各失守 33。实录开时漏弱 1，关后弱带多报 62，两视图强线均无失守。错误可同对共现。原验证候选原地复算 113,445 个两源可判帧，FLDNet／稠密 f＋H／A 同帧双中分别为 104,116／112,947／32,472。FLDNet 回升参考使用原门限读数与冻结间隙连接配置。

B 已完成八轮、10,176 次更新、81,408 次曝光。全序列摘要与 A 相同，骨干前后探针特征逐位一致。训练耗时 1,925.2 秒，42.28 视图/秒，取数和传输 95.7 秒，CUDA 峰值保留 1.68 GiB。末 100 步平均实例／状态／中心／报告损失为 0.0864／0.3515／0.5375／0.2889。共 9 个检查点从共享归档读回校验，末步 SHA-256 `99e42d21273d1b3782dcad71126b56e8ce9424c97bdfc6bf250695591ea7b363`。[末步校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/step-10176/SHA256SUMS)

| 训练背景 | 中心帧 | 可报告正例帧 | 审核关断负例帧 | 同源重复负例帧 | 已知错位负例帧 | 已知背景负例帧 |
|---|---:|---:|---:|---:|---:|---:|
| 合成 | 20,640,704 | 10,207,306 | 491 | 6,963,259 | 333,039 | 15,361,675 |
| 实录注入 | 5,554,844 | 2,686,840 | 149 | 2,044,904 | 46,767 | 0 |

中心帧按源与实际视图曝光计数。报告类别按每次曝光中至少有一个槽产生该标签的帧计数，类别可同帧共存。末步权重在另一空闲 A100 1 号卡导出 4,640 母的候选。原验证完整标注的 2,160 母、552,960 帧用于选定 B 的唯一门限 `0.986151397228241`。A 保留 `0.7325382828712463`。开关补集和回升只使用各臂冻结门限。

### 第三轮冻结比较

| 独立开关补集 | 方法 | 成功对 | 开时漏弱 | 关后弱带多报 | 开时失强 | 关时失强 |
|---|---|---:|---:|---:|---:|---:|
| 合成 83 对 | FLDNet | 46 | 3 | 32 | 1 | 3 |
| 合成 83 对 | 稠密 f＋H | 4 | 0 | 79 | 0 | 0 |
| 合成 83 对 | A | 9 | 40 | 5 | 33 | 33 |
| 合成 83 对 | B | 26 | 23 | 23 | 18 | 7 |
| 实录注入 98 对 | FLDNet | 73 | 4 | 20 | 4 | 3 |
| 实录注入 98 对 | 稠密 f＋H | 7 | 0 | 91 | 0 | 0 |
| 实录注入 98 对 | A | 35 | 1 | 62 | 0 | 0 |
| 实录注入 98 对 | B | 0 | 98 | 0 | 98 | 98 |

一对成功要求开时两源一对一命中、关时强线命中且原弱带无额外报点，错误类别可共现。合成 41 母中 B 相对 A 新增成功 23 对、失守 6 对，按母重采样的差为 +20.48 个百分点，95% 区间 [+2.90, +37.78]。实录 39 母、23 份录音，新增零、失守 35 对，按录音重采样为 −35.71 个百分点，95% 区间 [−51.43, −20.79]。总成功数 A 44/181、B 26/181。

| 同预算逐帧指标 | FLDNet | 稠密 f＋H | A | B |
|---|---:|---:|---:|---:|
| 完整标注总体命中 / 235,004 | 225,324 | 234,477 | 135,881 | 168,830 |
| 两源可判帧同帧双中 / 113,445 | 104,116 | 112,947 | 32,472 | 47,315 |
| 合成近邻弱帧命中 / 84 | 42 | 83 | 30 | 53 |
| 实录注入近邻弱帧命中 / 140 | 67 | 134 | 119 | 0 |
| 孤立线命中 / 8,114 | 7,972 | 8,090 | 8,099 | 8,100 |
| 孤立线重复报点 | 0 | 881 | 1 | 0 |
| 完整标注总体重复报点 | 1 | 26,258 | 22,277 | 22,482 |
| 完整标注总体误报点 | 28,002 | 27,985 | 28,002 | 27,541 |

B 用 49.81 个误报点/千帧。完整标注空母 64 个、16,384 帧，B 零报点。按 A 的母键、帧、源逐点核查，合成近邻新增 34、失守 11，实录注入新增 0、失守 119，孤立线新增 1、失守 0。总体命中与同帧双中提高，开关配对总成功下降、总体重复增加、近邻保护失守。冻结检测主假设未通过。

| 回升分母 | 方法 | 接对 | 错邻 | 丢失 | 弃判 |
|---|---|---:|---:|---:|---:|
| 全部 601 | FLDNet | 261 | 12 | 228 | 100 |
| 全部 601 | 稠密 f＋H | 539 | 2 | 36 | 24 |
| 全部 601 | A | 330 | 65 | 32 | 174 |
| 全部 601 | B | 0 | 0 | 601 | 0 |
| 固定四锚 578 | FLDNet | 259 | 12 | 209 | 98 |
| 固定四锚 578 | 稠密 f＋H | 539 | 2 | 23 | 14 |
| 固定四锚 578 | A | 329 | 65 | 17 | 167 |
| 固定四锚 578 | B | 0 | 0 | 578 | 0 |

FLDNet 和稠密参考的轨迹 ID 使用冻结间隙连接器，A/B 使用槽号。完整标注假轨迹数为 501／737／223／58，B 通过 540 上限，回升接对为零。

### 实录零报的原分核查

B 的原验证实录注入近邻有 121/140 个弱帧在门限前可匹配。独立实录开关 98 对中，原始中心开时可同时匹配强弱 97 对，关时可匹配强线 98 对。容差内候选的最高报告分中位数为开时弱线 0.7936、开时强线 0.8174、关时强线 0.8212。开、关两视图在可判帧均没有槽超过 0.98615。原验证的 2,480 个实录母、634,880 帧也全部零报。此轮实录失守定位到最终报告分在共同预算门限下整体被截断。开关局部负例和已知注入监督如何影响跨背景分数，仍需独立对照才可归因。

全程一次正式拟合、一次冻结工作点评价。测试集和大连原生录音未参与。原分、逐母缓存和数据在 node09，本轮检查点与摘要已发布并校验。复现使用归档源码快照、`controller.sh`、`args.sh`、`switch-args.sh` 及冻结输入。同一路径保留阶段设备、验证导出和开关评分的身份摘要。

[训练和逐轮计数](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/training.json) · [开关 A](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/switch-a.json) · [开关 B 与母场景配对](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/switch-b.json) · [基线开关](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/switch-references.json) · [主表与保护差集](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/ab-comparison.json) · [逐事件归属](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/recovery-identity.json) · [归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-switch-20261123a/validation/SHA256SUMS)

## 第二轮冻结复核与当时提出的第三轮修正

| 缺口 | 证据及其边界 | 下轮只改什么 |
| --- | --- | --- |
| 两条线的可定位标签被绑在一起 | 制标先要求两源都有观测峰及峰间谷，两源随后共用这个判据。强峰仍清楚时也可能失去正标签。验证漏掉的 99,123 个真点中，97,685 个在现行规则下本来就满足中心正例条件（若槽成功配对）。仅扩大正标签范围无法解释整个差距。[制标](../../../scripts/trajectory_attribution_v2.py) · [逐点核查](../../../evidence/line-query-20261123/overall-miss-audit.json) | 每条分量用自己的可归属峰和锚帧判断可定位。共享峰只支持有证据的中心。只关弱线的配对同时教弱线消失、强线仍在。 |
| 正确中心的报告分低于同源重复 | 原门限下命中 135,881/235,004。95,256 个漏点已有容差内且可定位状态胜出的槽，3,630 个无容差内中心，237 个止于状态。阈值 0.70 追回 33,932 点，同时增加 16,152 个虚警，其中 14,266 个是重复。追平 FLDNet 的 225,324 个命中至少需 182,827 个虚警，原预算为 28,002。[原评分器复算](../../../evidence/line-query-20261123/threshold-data.json) | 用唯一归属及当帧中心是否命中直接监督最终报告分，让被压低的真候选也能升分。原验证预算与匹配规则继续共用。 |
| 逐帧有人命中，整段却可能换了槽 | 事后用真值挑选、忽略虚警和分数时，每帧可换槽的几何上限为 231,374；同一源全片固定一个不同槽，上限为 223,942。该上限也低于 FLDNet 的逐帧命中 225,324。32 槽在 601 次回升中接对 330、错邻 65，原接续为 539、2。[固定身份上限](../../../evidence/line-query-20261123/fixed-slot-coverage.json) · [历史主表](../../../evidence/line-query-20261123/comparisons.json) | 冻结谱图骨干，允许 query 和中心更新，整段固定物理 ID；谷中可缺测，回升考同一 ID。 |

实录背景注入的 634,880 帧中，600,288 帧报满 32 槽。原生线没有全标，这个数说明激活饱和；能判为同源重复或弱线误开的位置须有注入或开关证据。原工作点合成弱线为 30/84，门前上限 80/84；实录弱线为 119/140，21 个漏帧均无容差内中心。降低阈值不能生成这些中心。[逐点核查](../../../evidence/line-query-20261123/overall-miss-audit.json) · [冻结运行汇总](../../../evidence/line-query-20261123/comparisons.json)

## 第三轮立项时的四篇根文档回写记录

用户审阅了逐点漏检、固定槽上限和降阈虚警三次讨论，本次明确要求整理并更新四篇。核心稿把“单线仍可定位、弱线是否另有证据”写成可观察的成功条件；文献稿交代唯一实例匹配和检测分数与定位质量对齐的依据；计划稿用一次开关 A/B 替代已经完成的稠密 C 待办；结果稿并列同预算主表、历史接续与三次只读复核。下列第一、二轮登记继续作为执行记录。

本次交接从 9 份归档汇总重新生成同预算对照表，并从冻结验证读数重算整体漏点、固定槽覆盖、阈值与虚警。三份诊断与原结果逐字节一致，相关的 67 项测试通过。正式制数入口及独立开关补集的原始脚本已随证据发布；录音、逐母缓存及权重仍按原运行清单读取。[证据索引与复算命令](../../../evidence/line-query-20261123/README.md)

**九槽首轮的训练回放。** 合成训练单线 1,637 帧全部有可定位中心却零报，实录单注入训练回放则在 4,096 帧逐帧报满九槽。正式验证的 63 个实录近邻漏帧中，58 帧有槽落到强邻线。扩容轮据此分别检查真线所有权、实际激活数与中心覆盖。[训练分数拆解](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-fit-review-20261123a/training-probe.json) · [逐槽定位核查](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-fit-review-20261123a/cache-audit.json)

## 32 槽第二轮执行

沿用 `codex/line-motion-correspondence`、HEAD `e9c887b`。新增 32 槽、96 维三层解码、置信度加中心的整段匹配、正空槽分组 BCE 及开关审计的局部重复损失。复用原骨干、输入和评分器。推理产物单列存在分、三态、中心及乘积分。

- **锁定。** node09 ext4 工作根 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-32-20261123a`，直接读取当地原训练/验证及既有 576 母补集。冻结摘要 `19dea04d6f3876bb91f4aa9bce2f468f6a5e33413c3fcaa62e6035c67e7c0590`，19,200 项前缀 `f2092a95…7317b`，完整流 `83b36b12…b4c9`。锁定两组各 16 个单线母以及 7／8／9 源各 48 母。补集按源生成记录的 `request.p.recording` 识别合成背景，预检修了读取方的字段假设，沿用原始清单及数据。
- **边界验收。** 四项 CPU 测试通过。A100 前后向包含空片、展宽单线、可辨近邻、九源、过谷及已审计关闭，损失 7.4563，梯度有限。三态张量 `[7,32,256,3]`、频格及偏移各 `[7,32,256,256]`。可训练参数 519,750，预检 CUDA 峰值保留 1.34 GiB。实录局部损失只传状态梯度，重叠邻域屏蔽通过独立边界测试。
- **一次正式运行。** `2026-11-23T17:12:09+08:00` 启动，podID=4、A100 1 号 `GPU-ea8dd964-6710-1c7d-81c4-75d9166fa840`、UID 0、`/opt/conda/bin/python`。seed 42，AdamW 1e-4，有效 batch 8，4 workers，8 完整轮，10,176 次更新。控制器 PID/PGID `415127`、训练 PID `415128`、归档 PID `415253`。第 1 步四项损失为 0.9721／1.1295／5.5112／0.0000。登记命令、源码及预期终态在本地 `train-registration.txt`、`source.sha256` 和 `log/26-11-23/direct-line-query-32/`，检查点发布路径 `/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a`。**DO_NOT_RELAUNCH: YES**。
- **进行中。** 前两轮完成，1,272、2,400、2,544 步检查点已从归档读回校验。[2,544 步校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/step-2544/SHA256SUMS) 第 2,400 步在原训练进程完成 32 个固定单线回放，原分 SHA-256 `804f073f…abbc`，同时核对了检查点摘要。合成回放 11/16 个几何配对槽为存在分最高槽，配对及其余最大值的中位数为 0.96906／0.63350。实录回放为 0/16 和 0.99147／0.99753。这一读数未经过门限。图册和摘要发布器 PID `415736` 已登记待评分。
- **训练终态。** 8 轮各实际读取 10,176 视图，共 81,408 次、10,176 更新。完整流 SHA-256 为 `83b36b12524165a68cc8270288ca88668dfc8a76fa0bc607030af7bbe2feb4c9`。冻结骨干的前后探针特征逐位一致。训练耗时 1,871.6 秒，43.50 视图/秒，取数及转移累计 85.2 秒，CUDA 峰值保留 1.68 GiB。末 100 步实例／状态／中心／局部损失均值为 0.1199／0.2948／0.6147／0.0000，局部项全程均值 0.02494。8 个轮末和第 2,400 步共 9 个检查点均从发布档案校验。源权重、冻结数据与前序产物均已保留。[末步校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/step-10176/SHA256SUMS)
- **末步回放。** 在原训练进程保存 32 个固定单线母和 144 个多源母原分。末步权重摘要 `ddce63391c52f13f0b6b0f473d824ef1a4aff9b5a5d2b08d9ef942c90ce7d3ad`，回放缓存摘要 `48a92230ae1e3d50204265d6fe7a20a31a4eaaea3c85cd27e24e0ac9f3fcdcb7`。
- **验证终态。** 末步固定权重已一次导出 4,640 个冻结验证母。唯一阈值为 `0.7325382828712463`，按 2,160 个完整标注母、552,960 帧的 28,002 误报点上限选取。以下各组、训练回放和回升使用同一阈值。训练、导出、评分、图册与归档进程均以 0 退出。

| 训练背景 | 视图曝光 | 匹配正槽 | 已知空槽 | 忽略槽 | 可定位中心帧 | 活动不可定位帧 | 审核关闭帧 | 局部负例帧 / 槽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 合成 | 62,208 | 130,968 | 1,716,328 | 143,360 | 16,145,240 | 3,989,680 | 684 | 584 / 2,640 |
| 实录注入 | 19,200 | 35,304 | 0 | 579,096 | 4,397,844 | 0 | 252 | 221 / 1,721 |

局部负例帧以每次视图曝光计数。第 1／3／5／7 轮分别选择合成 147／151／141／145 帧、实录 53／53／56／59 帧。其他轮次没有符合局部负例选择规则的余槽帧。

### 训练拟合与按需激活

| 固定训练回放 | 原 9 槽 | 32 槽第 2,400 步 | 32 槽末步 |
|---|---:|---:|---:|
| 合成孤立线恰报一条且命中 / 1,637 | 0 | 1,637 | 1,637 |
| 实录单注入线命中 / 1,449 | 1,250 | 1,335 | 1,383 |
| 实录单注入满槽帧 / 4,096 | 4,096 | 3,840 | 3,840 |
| 合成 7 源可靠源帧命中 / 39,417 | — | — | 28,378 |
| 合成 8 源可靠源帧命中 / 50,469 | — | — | 34,865 |
| 合成 9 源可靠源帧命中 / 48,161 | — | — | 32,347 |

几何配对独立于置信度。合成孤立线末步 16/16 个配对槽持有最高存在分，配对联合分中位数 0.9943，其余槽最大联合分中位数 0.0082。实录单注入末步仍为 0/16，两个联合分中位数为 0.9929／0.9987。实录单注入的 16 片中，15 片活跃 32 个槽、1 片活跃 30 个槽。1,351 个有注入真线的帧有多个点落在注入线的 ±0.75 Hz 容差内。合成 7／8／9 源每组 48 母，末步逐帧报点数范围分别为 4–9、1–11、1–11。各组的真值与报点数联合直方图、两次回放的得分分位数见[训练回放](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/replay-summary.json)。这部分是训练拟合诊断。正式验证每片已标源数最多为 2。

### 冻结验证主表

| 指标 | FLDNet | 稠密 f＋H | 9 槽 | 32 槽 |
|---|---:|---:|---:|---:|
| 合成近邻可见弱帧 / 84 | 42 | 83 | 54 | 30 |
| 实录注入近邻可见弱帧 / 140 | 67 | 134 | 77 | 119 |
| 孤立线命中 / 8,114 | 7,972 | 8,090 | 0 | 8,099 |
| 孤立线重复报点 | 0 | 881 | 0 | 1 |
| 完整标注总体命中 / 235,004 | 225,324 | 234,477 | 130,939 | 135,881 |
| 完整标注总体重复报点 | 1 | 26,258 | 27,716 | 22,277 |
| 完整标注误报点 | 28,002 | 27,985 | 28,002 | 28,002 |

32 槽在 64 个完整标注空母上零报点。合成弱帧／实录弱帧／孤立线逐点失守 53／15／1，新增 0／0／10。检测增益和报点精简的保护条件都未通过。合成近邻 54 个漏帧中，4 帧缺容差内中心、50 帧有可定位候选但低于统一门限。实录注入近邻 21 个漏帧全部缺容差内中心。孤立线 15 个漏帧中，8 帧缺容差内中心、7 帧分数未过门。

| 实录验证已知注入数 | 母场景 | 总帧数 | 报满 32 槽的帧 | 满槽片数 |
|---|---:|---:|---:|---:|
| 0 | 32 | 8,192 | 7,680（93.75%） | 30 |
| 1 | 32 | 8,192 | 7,680（93.75%） | 30 |
| 2 | 2,416 | 618,496 | 584,928（94.57%） | 2,285 |

表中满槽片指整片启用过 32 个槽，共 600,288/634,880 实录帧当帧报满。实录只标注注入线，原生背景中的未知线未计入完整标注误报预算。结合固定单注入回放中的容差内重复，实录激活仍高度饱和。[逐帧槽数分布与门前覆盖](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/validation-activation.json)

| 回升分母 | 方法 | 接对 | 错邻 | 丢失 | 弃判 |
|---|---|---:|---:|---:|---:|
| 全部 601 事件 | 稠密 f＋H＋原间隙连接 | 539 | 2 | 36 | 24 |
| 全部 601 事件 | 9 槽 | 261 | 78 | 109 | 153 |
| 全部 601 事件 | 32 槽 | 330 | 65 | 32 | 174 |
| 原四锚齐全 578 事件 | 稠密 f＋H＋原间隙连接 | 539 | 2 | 23 | 14 |
| 原四锚齐全 578 事件 | 9 槽 | 261 | 78 | 88 | 151 |
| 原四锚齐全 578 事件 | 32 槽 | 329 | 65 | 17 | 167 |

稠密臂原接对的 539 事件中，32 槽保住 317、错邻 59、丢失 15、弃判 148。完整标注假轨迹数为 223，低于预定的 540 上限。回升仍落后原间隙连接。扩容、解码容量、监督与训练量同时变更，结果以整体方案解释。训练回放显示合成单线的槽竞争可改善。实录满槽和合成近邻门限失守仍限制冻结验证，缺少分辨十条以上线谱的独立数据。

### 产物与停止

[末步检查点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/step-10176/step-10176.pt) · [训练和逐轮分母](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/training.json) · [冻结主表和保护差集](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/result.json) · [逐事件归属](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/recovery-identity.json) · [四例 256×256 全谱图及近邻局部](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/figures/direct-query-cases.pdf) · [目标侧校验清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-32-20261123a/validation/SHA256SUMS)

源码快照、冻结清单、命令参数和原分摘要保存在同一归档目录。node09 工作根保留验证及训练回放的原始分数。复核入口是在冻结快照中以 `/opt/conda/bin/python -m scripts.direct_line_query_control` 按阶段传入 `args.sh` 的参数。本轮一次正式拟合、一次冻结验证已收口。独立测试集和大连原生录音均未参与。

## 九槽首轮冻结验证（已完成）

分支 `codex/line-motion-correspondence`，HEAD `e9c887b`。按[任务书](prd.md)、[设计合同](design.md)和[执行计划](implement.md)激活。本轮是冻结骨干、增加多源补集的系统对照。

预检工作根为 node09 podID=4 的 ext4 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-20261123a`，容器 UID 0，`/opt/conda/bin/python`。576 母补集来自既有 hx4 短段对照的本地 `supplement/train`，直接流式传到 node09，1,017 份视图按清单逐文件核验。原正式训练清单 `bd14bbf0…`、补集清单 `ee573859…`、源数合同、训练与验证母键及录音分离通过。复用短段读取器的次序与前 2,400 批，冻结 19,200 视图摘要 `f2092a95ac60ef43b812952f08bde52c8b6d7279b600d5b545c0af797ba7317b`。原验证 A 锁、主表和档案身份一致。`frozen.json` SHA-256 为 `96f3046b4d6c54076f6d7b8c03e9fddf477f5ffcde6c8e70388a2acce6344200`。

[模型头](../../../src/model/direct_line_query.py)直接读取冻结骨干的门限前双路谱图特征。9 槽、24 维特征，全片注意力为各槽取上下文，逐帧沿频率聚合，随后以双向时序卷积更新逐帧表示。输出整段实例、三态、频格及有界亚格偏移。存在性与状态只保留可定位最高分时的原定义乘积分数。配对优先用谷前可靠帧，匈牙利一次匹配贯穿片段。已审核关闭帧沿用训练审计，活动不可定位只在有两侧同源观测和当前独占峰证据的合成帧标正状态。其余不可判项屏蔽。两项 CPU 检查通过，覆盖 9 源、空槽、未知背景、不可定位帧无中心梯度及回升同槽。

启动时 node09 四卡均有计算进程，A100 启动门槛未放行。正式运行使用 hx4 空闲 A40 0 号卡（UUID `GPU-7f92f70c-351e-3d70-c06f-c3981521b5ba`），容器 UID 0，`/workplace/conda/bin/python`。工作根为 DSS8440 的 ext4 `/data/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/direct-line-query-20261123a`。hx4 未挂载 node09 本地文件系统，复用 hx4 已有的训练和验证本地副本。只从 pod 流式补齐两份小型审计 JSON，重新核验得到相同冻结清单摘要。A40 有限前后向预检覆盖 0、1、3、9 源、实录未知及过谷情形，损失 4.5720，梯度有限。

2026-11-23 16:01（北京时间）正式启动一次，seed 42、batch 8、4 workers、AdamW 1e-4 和 2,400 批，只训练新头。hx4 控制器 PID/PGID `1349133`，训练 PID `1349134`。运行根的 `train-registration.txt`、`source.sha256`、各阶段 PID/exit 与 `log/26-11-23/direct-line-query/` 记录身份。第一步和第 100 步损失有限，训练到第 2,400 步正常退出。实际消费 19,200 视图与锁定顺序 SHA-256 一致，骨干训练前后探针特征逐位一致。预算、数据和推理协议与原任务一致。DO_NOT_RELAUNCH: YES。

## 正式拟合与归档

新增 7,782 个可训练参数。A40 拟合耗时 491.9 秒、39.0 视图/秒，取数及传输累计 14.9 秒，CUDA 峰值保留 1.21 GiB。首个 100 步平均实例／状态／中心损失为 0.5618／0.8702／2.5496，末 100 步为 0.3567／0.2862／0.6303。训练有效计数如下，按训练视图计数。

| 分组 | 视图 | 实例槽 | 已匹配源 | 状态帧 | 中心帧 | 不可定位帧 | 已审核关闭帧 | 无锚源 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 合成 | 14,676 | 123,765 | 30,963 | 4,758,847 | 3,817,393 | 941,299 | 155 | 1,965 |
| 实录注入 | 4,524 | 8,305 | 8,305 | 1,038,206 | 1,038,153 | 0 | 53 | 727 |

1,200 和 2,400 步检查点均已从本地暂存至 GPFS 后发布，并从目标侧档案读回校验。[1,200 步摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/step-1200/SHA256SUMS) · [2,400 步摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/step-2400/SHA256SUMS)

## 冻结验证结果

末步权重 SHA-256 为 `71d7a4835becb6e3ab364e21fca2a3c9c14fa49d40da54a856a7c30f1b15fbb8`。4,640 个冻结验证母按原清单逐文件校验并导出，原分摘要为 `2ed56441571982ce79a11acbd1e57ec656018ad35f29b8adb59b5ade042adb2b`。现有评分器在完整标注的 2,160 母、552,960 帧上按 28,002 误报点上限选择 `0.30474555492401123`。逐帧 ±0.75 Hz 一对一匹配。下表的实录背景注入只统计已知注入线的检出。

| 指标 | FLDNet | 稠密 f＋H | 直接读谱 9 槽 |
|---|---:|---:|---:|
| 完整标注总体命中 / 235,004 | 225,324 | 234,477 | 130,939 |
| 合成近邻可见弱帧 / 84 | 42 | 83 | 54 |
| 实录背景注入近邻可见弱帧 / 140 | 67 | 134 | 77 |
| 孤立线命中 / 8,114 | 7,972 | 8,090 | 0 |
| 孤立线重复报点 | 0 | 881 | 0 |
| 完整标注总体重复报点 | 1 | 26,258 | 27,716 |
| 完整标注总体误报点 | 28,002 | 27,985 | 28,002 |

合成近邻、实录近邻和孤立线分别失守 29、57、8,090 个原受保护命中，三组均无新增。孤立重复清零伴随整组零报点。完整标注的 27,716/28,002 个误报是距已匹配真线不超过 0.75 Hz 的多余报点。检测预注册门槛未通过。

| 回升分母 | 方法 | 接对 | 错邻 | 丢失 | 弃判 |
|---|---|---:|---:|---:|---:|
| 全部 601 事件 | 稠密 f＋H＋原间隙连接 | 539 | 2 | 36 | 24 |
| 全部 601 事件 | 直接读谱 9 槽 | 261 | 78 | 109 | 153 |
| 原候选四锚均覆盖的 578 事件 | 稠密 f＋H＋原间隙连接 | 539 | 2 | 23 | 14 |
| 原候选四锚均覆盖的 578 事件 | 直接读谱 9 槽 | 261 | 78 | 88 | 151 |

原有 539 个接对事件中，253 个仍接对、73 个错邻、81 个丢失、132 个弃判。完整标注假轨迹从 737 降至 28，低于 540 上限，同时回升正确数和逐帧命中下降。逐事件身份文件保留了两臂谷前配对和四锚的原始判定。

### 门限前后核查

对每个已标注目标帧，依次核查任一槽的中心是否进入 ±0.75 Hz、其中是否存在可定位状态胜出、其乘积分数是否严格超过冻结阈值及最终一对一命中。直接从同一原分缓存计算，下表按首个失败环节记数。

| 目标组 | 中心不进容差 | 可定位状态未胜出 | 分数未过门 | 一对一失配 | 命中 |
|---|---:|---:|---:|---:|---:|
| 孤立线 | 5 | 0 | 8,109 | 0 | 0 |
| 合成近邻弱帧 | 3 | 0 | 27 | 0 | 54 |
| 实录背景注入近邻弱帧 | 63 | 0 | 0 | 0 | 77 |

孤立线的可定位匹配槽最高乘积分数为 0.27044，中位数 0.24315，均低于共用门限 0.30475。实录近邻中进入弱真线容差的 77 帧最低分为 0.85085，63 个漏帧的所有槽中心已偏出容差。合成近邻的 30 个漏帧有 27 个止于分数门，3 个止于中心。结果显示两个不同的首要失效点。一次系统对照不足以把差值归因给具体状态标签、损失权重或骨干特征。

### 复现和交付

- 复用本地运行根的 `args.sh`。在该次源码快照中以 `/workplace/conda/bin/python -m scripts.direct_line_query_control {freeze,dry-run,train,export,score}` 为入口，分阶段传入同一组绝对路径参数。已完成运行可直接核对 `result.json`、`recovery-identity.json` 和 `readout.json`。后者记录原始候选文件 SHA-256，供本地复核。
- [训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/training.json) · [冻结评分与保护差集](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/result.json) · [门限核查](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/gate-audit.json) · [逐事件身份](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/recovery-identity.json) · [归档校验清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/SHA256SUMS)
- [四例 256×256 全谱图与局部放大](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-20261123a/validation/figures/direct-query-cases.pdf)。包含合成近邻、实录近邻、孤立线及回升失守。同例各面板共用色标，横轴频率，纵轴时间。

训练、验证和案例交付已完成，结论为未通过。评价只使用冻结验证集，原始数据与候选缓存在各自本地盘。独立测试集和大连原生录音未参与。
