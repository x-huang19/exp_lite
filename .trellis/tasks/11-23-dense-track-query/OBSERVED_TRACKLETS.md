# 观测短段 query 正式对照

**终态：保留原接续规则，结束本轮。** 一次正式训练约 47 分 30 秒，19,200 个视图，全部 2,400 批有更新，接续标签 69,970 个、新身份标签 36,440 个。一次冻结验证用时 12 分 45 秒，退出 0。按原缓存逐点对上 10,709,514 个报点，逐个复核 83 个合成弱帧、134 个实录背景注入弱帧和 8,090 个孤立命中。单线重复同为 881，完整标注的误报点同为 27,985 / 552,960 帧。A40 重算所得频率和分数有浮点差异，验证两臂的候选、频率及分数均取自经摘要核对的原 A100 缓存。

| 冻结验证 | 原接续 | 短段 query |
| --- | ---: | ---: |
| 601 事件接对／错邻／丢失／弃判 | 539／2／36／24 | 498／1／39／63 |
| 四锚有候选的 578 事件，接对／错邻／丢失／弃判 | 539／2／23／14 | 498／1／31／48 |
| 完整标注 2,160 母的假轨迹（上限 540） | 737 | 597 |

原接对事件保住 497 个，25 个转弃判、17 个转丢失；三者合计 539。42 个退化事件均有谷前、谷后四个候选，而且 query 已锁到谷前目标身份。另有 1 个原丢失事件接对，净少 41。假轨迹少 140 条，仍超预算 57 条。例 `26121047_23` 在第 64、68 帧的原轨迹约 160.40、160.39 Hz，第 99、101 帧同一 ID 在规则下仍约 160.35、160.39 Hz，query 的同一 ID 在两帧均缺测。失分集中在跨谷身份，逐帧候选保留完整。按预注册条件停止该关联头；不据本轮外推实测泛化或多线拥挤场景收益。[冻结主表](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a/eval/comparison.json) · [逐事件结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a/eval/events.json) · [保护名单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a/eval/protected.json) · [训练记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a/fit/training.json) · [归档校验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a/archive.sha256)

训练已完成 2,400 次更新并核对本地与 GPFS 末步 SHA-256 `1f6e6060e95f4f29f9258e0f5f3391f683b5714de2e6f59341a2757399269738`。原控制器归档权重后在写标准输出时退出 141，未创建验证 PID、目录或日志。14:16:23 用归档内容一致的本地末步启动唯一的冻结验证，控制器 1342432，Python PID 1342440，命令见运行根 `validation-only.sh`。

13:26:55（上海时间）正式启动，hx4 控制器 PID/PGID 1338789，训练 PID 1338793。源码归档 SHA-256 `85bbf099e8ee9291ef19bc287029168068c23c47f1019b2b93b7240f4f3f4208`。原训练清单前缀 `bd14bbf0`，新增 576 母清单前缀 `ee573859`，原验证清单前缀 `8a8d3aef`，原保护名单锁前缀 `713b665d`。

2026-11-23，分支 `codex/line-motion-correspondence`，工作树 HEAD `e9c887b` 加运行源码快照。DO_NOT_RELAUNCH: YES。运行名 `tracklet-assoc-formal-20261123a`。沿用[观测短段设计](../../../docs/design/observed_tracklet_association.md)。原训练集加独立 48 根训练补集，seed 42、batch 8、最多 2,400 批，冻结 f＋H，优化器只收关联头参数。

node09 四块 A100 均有在跑进程，每卡约 19 GiB 已占用。后备环境为 hx4 的单块 A40 GPU0，UUID `GPU-7f92f70c-351e-3d70-c06f-c3981521b5ba`，项目解释器 `/workplace/conda/bin/python`，UID 20240803。独立运行根 `/data/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a`；正式命令见其 `formal.sh`，训练和验证日志在 `logs/`。归档根 `/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/tracklet-assoc-formal-20261123a`。训练读原 9,600 母与 576 个新增合成母；验证读原 4,640 母和 A100 冻结的连续中心及分数缓存，仅重算关联头所需的局部特征和 H。验证逐项核对原锁内母键、帧与源，并核对每个报告点的原格及频率。601 个事件中接对至少 539、错邻至多 2、假轨迹至多 540，三项同时成立再继续。终态为末步 `fit/head.pt`、训练收据、冻结对照表、保护名单和逐事件结果。
