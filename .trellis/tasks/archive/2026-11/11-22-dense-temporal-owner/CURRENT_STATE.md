# 执行检查点

分支 `codex/line-motion-correspondence`，HEAD `e9c887b`。本次规则见[任务书](prd.md)。仅重放 node09 已有原权重输出、H 缓存和验证真值。node09 的 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence/dense-temporal-owner-20261122a` 为本次目录，上一实验同级 `dense-shape-owner-20261122a` 为冻结输入。使用 UID 20240803、`/opt/conda/bin/python`、单 CPU 进程。入口 `scripts.dense_temporal_owner <工作父目录> <本次目录>`，源码及注册记录落盘后启动，终态为退出码、result.json、逐母、逐对和逐弱帧记录。DO_NOT_RELAUNCH: YES。
## 启动

首次远程调用在评分进程启动前遇到 DNS 解析失败。核对目录和进程后继续。两项边界检查通过，覆盖仅单侧支持、同线重复、等于边界和首末帧。上海时间 26-11-22 22:49:56 开始，PID/PGID 322025，Python PID 322028。冻结判据源码 SHA-256 `96ac10d2abf7a4a56b361aa7cecc91996ded94c1bc4a401ab043f28b19304d81`。
## 结果与决定

CPU 进程退出 0。逐母复现上次单帧计数，并从 2,160 母的记录独立加总复核。已知不同源的 20 对来自 17 母，前后两侧都有独立延续的仅 1 对，保住 1/20；仅前侧、仅后侧各 4 对，两侧均无支持 11 对。保住的是 `26122040_16` 帧索引 250。84 个可见弱帧中，原始、单帧、加时序保护分别同格命中 83、75、75；此前丢的 8 帧一帧也未追回。按连续中心一对一匹配，原始 50,458 个重复报告、单帧 1,249 个、本次 1,254 个，相比原始减少 49,204（97.51%）。共撤销 72 个合并，包含不参与真值计分的区域，不能把 72 解释为救回 72 对真线。

未满足真双线和弱命中保护目标，止于验证，保留原稠密默认读出。只能确认独立双侧证据在这批紧邻冲突中少见；由现有分解无法断言其原因或更长时间窗的效果。未重训、修改阈值、调整半径或读测试集。[聚合结果](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-temporal-owner-20261122a/result.json) · [逐对记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-temporal-owner-20261122a/distinct-pairs.json) · [逐弱帧记录](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-temporal-owner-20261122a/weak-frames.json)
