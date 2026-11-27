# 等训练预算对照执行检查点

仓库中的实验清单、三方主表及两条基线训练收据可独立回读校验。[本轮冻结证据](../../../../../evidence/near-weak-fair-baselines-20261125a/README.md)

## 2026-11-27 终态

MDL 于上海时间 04:27 完成 53,280 步并归档末步权重，05:16 完成冻结评价，05:17 发布三方主表。两条基线的训练、归档、评价和汇表均成功退出。末步权重、训练收据、评价和主表的 GPFS SHA-256 均通过回读，主表与 node09 的原文件相同。该轮达到 PRD 停点。[三方主表](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/main/main-table.json) · [主表校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/main/SHA256SUMS) · [MDL 末步](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/mdl/step-53280/SHA256SUMS)

两条基线实读的首段更新前缀和随后五段排程均按冻结训练账核对。第 12,576、22,752、32,928、43,104、53,280 步处的主图、附带关弱图和整数顺序摘要逐段相同。与第七轮 A 的继承权重链对齐后，每法累计 53,280 次更新、426,240 次主图曝光、1,504 次关弱附带曝光。续训单卡用时 FLDNet 2.65 小时、MDL 37.83 小时，峰值保留显存分别为 1,952 和 9,660 MiB。[冻结训练账](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/input-lock.json) · [FLDNet 训练收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/training/training.json) · [MDL 训练收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/mdl/training/training.json)

### 冻结开发验证主表

验证共 4,640 母。工作点使用其中完整标注的 2,160 个合成母、552,960 帧，误报点上限为 28,002。近邻结果基于间距 1.5 至不足 3 Hz、弱线可单独定位的同一批 224 帧。双中要求同帧两个不同报告按 ±0.75 Hz 分别匹配两条线。

| 方法 | 冻结门限 | 误报点 | 合成弱线／双中（84 帧） | 实录背景注入弱线／双中（140 帧） |
| --- | ---: | ---: | ---: | ---: |
| 第七轮 A | 0.227810 | 27,801 | 82／82（97.6%／97.6%） | 102／96（72.9%／68.6%） |
| FLDNet | 0.950041 | 27,993 | 74／74（88.1%／88.1%） | 67／23（47.9%／16.4%） |
| MDL | 0.275316 | 27,997 | 0／0（0%／0%） | 4／0（2.9%／0%） |

| A 减基线 | 合成弱线／双中 | 实录背景注入弱线 | 实录背景注入双中 |
| --- | ---: | ---: | ---: |
| FLDNet | +9.5 [+2.3, +18.4] | +25.0 [+15.9, +33.3] | +52.1 [+39.8, +62.4] |
| MDL | +97.6 [+93.9, +100.0] | +70.0 [+63.0, +77.0] | +68.6 [+61.9, +76.5] |

差值与 95% 配对区间均为百分点。合成按 71 个母场景重采样，实录注入按 21 个录音组重采样。MDL 在工作点门限前的双中也是 0／224，门前可命中的弱线为合成 11／84、实录注入 4／140。该结果约束对当前单谱图适配及其框内梯度恢复的判断。[FLDNet 逐帧结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/evaluation/point-result.json) · [MDL 逐帧结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/mdl/evaluation/point-result.json)

### 三项边界

| 方法 | 开关整对成功（合成 83 帧／实录注入 98 帧） | 5–9 线留出近邻双中（38 帧） | 同组远间距开弱重复报点（12,288 帧） | 跨谷接对／错邻／丢失／弃判（601 项） |
| --- | ---: | ---: | ---: | ---: |
| 第七轮 A | 14／36 | 17 | 46,581 | 276／28／99／198 |
| FLDNet | 25／13 | 30 | 0 | 88／7／296／210 |
| MDL | 0／0 | 0 | 0 | 2／0／542／57 |

按 A、FLDNet、MDL 的顺序，合成开弱双中为 81、81、0，关弱残点为 67、56、0。实录注入开弱双中为 92、26、0，关弱残点为 58、25、3。10–17 线压力组的 12 个共同可判帧，近邻双中分别为 2、8、0。A 在冻结验证的自然近邻组找回更多弱线并报对更多双线，在 5–9 线留出中存在更少的双中和更多重复报点。跨谷使用各方法预先固定的接续规则，三项边界均沿用主表门限。[边界与逐帧主表](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/main/main-table.json)

## 2026-11-26 11:20 上海时间巡检

FLDNet 于 00:52 完成 53,280 步，累计读取 426,240 张主图及 1,504 张同母关弱附带图。五段的实际主视图、关弱视图及整数排程均通过核对，末步权重在 00:53 归档。验证、计分、开关、拥挤和回升均正常退出，01:00 发布评价。回读确认训练收据、末步权重和评价使用同一 SHA-256 `45f2f73c…e1aa9`，三个边界结果都沿用主表门限 0.9500414729。末段 6.90 步／秒，PyTorch 峰值保留 1,952 MiB。[末步权重](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/step-53280/SHA256SUMS) · [训练收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/training/training.json) · [评价归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/evaluation/SHA256SUMS)

MDL 在 node09 A100 1 号训练至第三段累计 30,452／53,280 步。30,384 步本地与 GPFS 权重摘要相同，归档 SHA-256 回读通过。从两臂同一步检查点重算实际排程，核对到 30,384 步一致。第三段前 7,632 次更新共享整数排程前缀 `4a747c26…702d94`。MDL 最近约 0.378 步／秒，峰值保留 9,660 MiB，按该速度剩余约 17 小时。训练、归档、评价等待器 PID 仍为 695374、695398、696621，统一汇表 PID 764669。**DO_NOT_RELAUNCH: YES**。末步归档后核对剩余训练顺序、冻结验证工作点并回读汇表。[MDL 归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/mdl/step-30384/SHA256SUMS)

### 已核验的等预算主表部分结果

在冻结开发验证中，工作点由 2,160 个完整标注合成母的 552,960 帧按 28,002 个误报点上限选定。下表只统计间距 1.5 至不足 3 Hz，弱线仍可单独定位的 224 帧。双中要求同帧两个不同报告分别匹配强线和弱线。

| 方法 | 误报点 | 合成弱线／双中，84 帧 | 实录背景注入弱线／双中，140 帧 |
| --- | ---: | ---: | ---: |
| 第七轮 A，53,280 步 | 27,801 | 82／82 | 102／96 |
| FLDNet，53,280 步 | 27,993 | 74／74 | 67／23 |

A 减 FLDNet 的合成弱线和双中均为 +9.5 个百分点，按 71 母配对的 95% 区间为 [+2.3, +18.4]。实录背景注入弱线为 +25.0 [+15.9, +33.3]，双中为 +52.1 [+39.8, +62.4] 个百分点，按 21 个录音组配对。MDL 末步结果待产出。[冻结主表键与 A](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/A-primary.json) · [FLDNet 末步读数及配对区间](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/evaluation/point-result.json)

在相同 224 帧和固定提峰读出下，FLDNet 从 2,400 步续至 53,280 步，合成弱线／双中从 42／41 至 74／74，实录注入弱线维持 67／140，双中从 64／140 至 23／140。实录门前双中由 94／140 至 23／140，逐帧有 80 帧失去双中候选、9 帧新增，说明损失已在固定提峰后、应用工作点门限前出现。弱线命中数相同，逐帧各新增和丢失 31 帧。[2,400 步参考](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/short-fldnet.json)

边界结果以下按 A／FLDNet 顺序记录。开关整对成功在合成组为 14／25（83 帧），实录注入组为 36／13（98 帧）。实录开弱双中为 92／26，关弱残点为 58／25。5–9 线留出的近邻双中为 17／30（38 帧），远间距开弱的重复点为 46,581／0（12,288 帧）。601 个跨谷事件中，接对为 276／88，错邻为 28／7，丢失为 99／296，弃判为 198／210。跨谷使用各自预先固定的接续规则；主表是逐帧频率点的直接评价。[A 边界](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/queued-evaluation/A-boundaries.json) · [FLDNet 开关](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/evaluation/switch-result.json) · [FLDNet 留出](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/evaluation/holdout-result.json) · [FLDNet 跨谷](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/evaluation/recovery-result.json)

## 2026-11-25 上海时间巡检及续跑

两条基线都完成了第一段 10,176 次续训更新，累计 12,576 步。实际读取的 81,408 张主图顺序相同，主视图 SHA-256 为 `83b36b12…e4c9`，整数排程为 `b2e12454…f12c4c`。该步的两份 GPFS 检查点通过回读校验。首段训练损失的前、后 100 步均值，FLDNet 为 0.06031 和 0.04988，MDL 为 0.19251 和 0.11065。验证使用各自 53,280 步末权重，训练损失单独不足以判定检出效果和过拟合。[FLDNet 断点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/step-12576/SHA256SUMS) · [MDL 断点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/mdl/step-12576/SHA256SUMS)

FLDNet 原进程在第二段累计第 12,587 步停止。用原源码、相同批次和 12,576 步权重复现。一个没有有效正标签的视图仍有有限的半精度 logits，半精度整图求和为 `-inf`，随后乘零得到 `NaN`；该批按母加权的 BCE 有限。将两处空结构分支的求和放到 FP32 后，该批结构损失为 0.156948，空视图总结构贡献为零。对应 256×256 回归同时核对单图、带配对视图及反向梯度，训练快照内 4 项测试通过。[同批复现](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet-recovery/fldnet-loss-diagnosis.json) · [修正源码及校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet-recovery/SHA256SUMS)

22:38 从已校验的阶段边界 12,576 步恢复 FLDNet。阶段二沿用原种子 42、主批 8、配对权重、原索引和阶段边界优化器初始化，重走未存档的短前缀。新身份记录带原检查点和原源码 SHA-256。当时四卡均有进程，按已授权的共享规则在 A100 0 号恢复，将 PyTorch 分配比例上限设为 0.20。FLDNet 训练、归档、评价和汇表 PID／PGID 分别为 764665、764666、764667、764669。MDL 仍由 PID／PGID 695374 在 A100 1 号运行，原归档与评价等待器继续工作。原失败日志及退出码保留。**DO_NOT_RELAUNCH: YES**。[恢复登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet-recovery/fldnet-resume-registration.txt) · [恢复后实测](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet-recovery/fldnet-resume-startup.txt)

22:43，FLDNet 日志达 13,876／53,280 步，约 4.32 步／秒，峰值保留 1,952 MiB。恢复后的第一个 13,848 步断点中，1,272 个新损失均有限，原报错步的实测损失为 0.04916，未发生 AMP 重试。权重、优化器、AMP scaler、CPU／GPU 随机状态和样本排程前缀悉数回读。该断点额外发布到 GPFS，SHA-256 复核通过并保留 node09 本地副本。MDL 日志达 13,276／53,280 步，约 0.365 步／秒，峰值保留 9,660 MiB，最新 GPFS 断点仍为 12,576。[恢复断点](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/step-13848/SHA256SUMS) · [断点与顺序核验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/step-13848/fldnet-resumed-checkpoint.json)

正常归档节奏在 15,120 步分别发布下一份。两个末步评价等待各自训练成功，按同一验证误报预算选工作点后再统一汇表。原始训练与评价数据继续留在 node09。

## 训练账和短预算回读　26-11-25

已核对稠密骨干、第三轮 B、第四轮 ranking、第五轮 frame、第六轮 exactly_one 和第七轮 A 的实际继承权重。A 累计 53,280 个成功更新、426,240 次主图曝光、1,504 次附带关弱曝光。两条基线从各自原 2,400 步权重继承，训练视图前缀均为 `d79463aa…bcac4`，各续 50,880 步。原主训练 9,600 母、扩充 576 母、验证 4,640 母、224 个主表母帧键和原计分器已锁定。训练角色与原验证、开关、多线留出及第九轮替换母核对通过。[训练账和冻结清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/input-lock.json)

A 原输出在原阈值复核为 27,801 个误报点，合成弱线与双中为 82/84、82/84，实录注入为 102/140、96/140。下表两行均为已有 2,400 步权重的短预算参考，统一按 28,002 点上限从验证缓存计算。

| 短预算 | 选定门限 | 实际误报点 | 合成弱／双中，84 帧 | 实录注入弱／双中，140 帧 |
| --- | ---: | ---: | ---: | ---: |
| FLDNet | 0.8998277187 | 28,002 | 42／41 | 67／64 |
| MDL | 0.5377864242 | 27,982 | 1／0 | 2／0 |

MDL 在同一 4,640 母的原缓存上通过权重、母键、网格、框坐标及频率点分数核验，适用原生框内梯度读出。低召回计入参考表。A 的开关、拥挤和 601 项回升参照已回读。[A 主值](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/A-primary.json) · [FLDNet 短预算](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/short-fldnet.json) · [MDL 短预算](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/short-mdl.json) · [A 边界](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/queued-evaluation/A-boundaries.json)

## 续训和评价登记

node09 容器 UID 0，本地 ext4 运行根 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a`，日志在运行根的 `log/26-11-25/near-weak-fair-baselines-20261125a/`。两臂均于 2026-11-25 14:37 上海时间启动。FLDNet 用当时空闲的 A100 0 号卡，PID／PGID 695372。MDL 用当时空闲的 1 号卡，PID／PGID 695374。分别为 2,015,004 和 31,266,109 个可训练参数。**DO_NOT_RELAUNCH: YES**。[FLDNet 登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/fldnet-registration.txt) · [MDL 登记](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/preparation/mdl-registration.txt)

两法都读通原空母和九源母。在真实的八个主视图加一个附带关弱视图上，附带母的两张图权重各为 0.5，维持八母预算。两法前后向损失和梯度有限，该核验的优化器更新数为 0。MDL 保持至多两图的连续微批，附带视图与主图权重不同时在微批边缘拆开，保留原生检测与梯度恢复的损失分母。FLDNet 继承原 BCE、局部结构损失和提峰插值。[附带视图逐项核验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/queued-evaluation/auxiliary-check.json)

两个首段 2,408 步检查点均已验证 SHA-256，并从 GPFS 读回权重、优化器和随机状态。首 8 次续训的实际整数排程摘要同为 `db3ed656…734f`。14:46 上海时间巡检时，FLDNet 日志达累计 5,800 步，约 54.6 主图／秒，峰值保留 1,440 MiB。MDL 日志达累计 2,600 步，约 3.3 主图／秒，峰值保留 9,656 MiB。这些是首段速度，后续受监督框数与负载影响。归档进程 PID／PGID 分别为 695397、695398。[FLDNet 4,944 步归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/fldnet/step-4944/SHA256SUMS) · [MDL 首个新归档](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/mdl/step-2408/SHA256SUMS)

末步评价控制器已登记，FLDNet PID 696616，MDL PID 696621，汇表 PID 696622。各法验证消费该臂经过核验的 53,280 步权重，按原工作点规则冻结门限，再用同一门限评价开关、拥挤及回升。汇表等两条臂都交出有效终态。长作业正在运行，等预算主表待末步产出。原始谱图及预测缓存留在 node09。[评价队列与校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/near-weak-fair-baselines-20261125a/queued-evaluation/SHA256SUMS)
