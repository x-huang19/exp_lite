# 运行登记

分支 `codex/line-motion-correspondence`，HEAD `e9c887b`。复用 node09 的原稠密末步、冻结验证缓存、上一任务原模型逐母计数和数据。对照定义在 [PRD](prd.md)。node09 四张 A100 均有其他进程，检查 hx4 与共享 A40 后选择同版本 Torch 2.0.1+cu117 的 hx4 空闲 A40，用于补读 H。冻结分数和中心取自原 A100 缓存。节点间只传必要的混合谱、候选索引和预测 H。

运行名 `dense-shape-owner-20261122a`，node09 工作父目录 `/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence`；hx4 使用 `/data/home/huangxian/experiment-work/exp_lite/exp_lite_motion_correspondence`。UID 20240803，node09 `/opt/conda/bin/python`，hx4 `/workplace/conda/bin/python`。入口 `scripts.dense_shape_owner`，顺序 prepare、predict、score。各阶段独立保存日志、进程与退出码；终态为 result.json 和逐母计数。无训练、随机抽样或测试评分。DO_NOT_RELAUNCH: YES。
## 冻结与进程

准备阶段首次包装器在进入数据读取前因缺少 `sys` 导入退出 1。修正启动命令后 PID/PGID 320322 退出 0。逐母重现 TP 232,033、FP 137,519、可见弱帧 83/84。两项聚焦检查通过，覆盖单模板、双模板、无谱形证据、冲突链与固定门限边界。hx4 A40 GPU0（UUID `GPU-7f92f70c-351e-3d70-c06f-c3981521b5ba`）谱形回放 PID/PGID 1284745、Python 1284748，退出 0。node09 CPU 成对评分 PID/PGID 320556、Python 320559。原臂与归属臂共享逐元素相同的入围分数和连续中心。
## 结果与停止决定

CPU 评分退出 0。在 2,160 个完整标注验证母中有 246,968 对进入谱形判别，818 条冲突边作为链保护；总删除 235,651 个过门格（含不计分区域）。原文同格 TP 从 232,033 降至 212,877，FP 从 137,519 降至 52,324。原本双线均同格命中的 48,610 个可定位自然近邻帧保留 41,024 个。用原项目连续频率一对一匹配，多余同线点从 50,458 降至 1,249，少 49,209 个（97.52%）；真线匹配数从 234,731 降至 234,720。两种口径单列。

原 83/84 个可见弱帧同格命中中，15 帧的弱真格实际参加两点判别，损失 8 帧，余 75/84。只在这 84 帧按冻结的连续中心一对一匹配复核，原始和判别后均 84/84 在 ±0.75 Hz 内。8 个失去同格命中的弱线都有邻格候选保住连续频率。例如 `26121000_13` 帧索引 58，真值 87.481 Hz，保留读数 87.685 Hz，该读数来自 88 Hz 格；原本 87 Hz 格的候选读数为 87.376 Hz。

只看能明确归属的冲突对：两候选各自只匹配同一条有效源且其余活动源均可定位时，共 50,379 对，合并 49,184 对。各自只匹配不同有效源时，共 20 对，20 对均被误合并。仅按两个原格都是真格统计，共 6 对，6 对均合并。这两个判据分母不同。单帧一／双谱形选择强烈倾向合并；同格弱命中保护和双线保护均失败，停止于验证，保留原稠密读出。两臂只有原始与本次归属版本，无法单独估计 H 相对同半径简单去重的收益。

[逐母与谱形校验清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-shape-owner-20261122a/archive.sha256) · [弱帧追踪](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dense-shape-owner-20261122a/weak-trace.json)
