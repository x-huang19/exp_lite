# node09 GPFS 反复中断：原始证据对齐

核对时间：2026-11-13 10:15，时区 Asia/Shanghai（日志为 +0800）。节点 node09：`10.20.1.212`；作业位于 Kubernetes `huangxian` 命名空间的 podID=4。所有行号均为对应节点原文件当前行号，原文件可能轮转；请以时间戳复核。

## 是否为同一个报错

**节点层面为同类重复故障**：多次出现 RDMA `IBV_WC_RETRY_EXC_ERR`、quorum 节点无响应、失去 GPFS 集群成员资格、卸载后重新挂载。时间与训练/推理中断相近，强烈支持共享存储通信故障影响了作业，但日志未证明具体硬件根因。

**应用层不能一概判为相同异常**：11月12日监督臂状态文件明确写有 `OSError(116, 'Stale file handle')`；11月13日干预日志为空，进程先为D等待、后为zombie，`/proc/87916/stat` 最后字段为30720，即wait status对应退出码120，不能从此推出本次也抛出了 `OSError(116)`。11月5日两次训练日志没有 traceback；控制进程退出码120也不能证明当时抛出相同异常。输出流关闭错误可以导致Python退出码120，但本次无异常栈，仅为可能性，非已证实原因。

## 最新原始日志：2026-11-13 09:04–09:06

node09 原文件：`/var/adm/ras/mmfs.log.2026.11.12.10.02.06.node09`（`/var/adm/ras/mmfs.log.latest` 当前指向此文件）。

```text
行826  2026-11-13_09:04:37.073+0800: [E] VERBS RDMA closed connection to 10.252.0.24 (gpfs04.inspur.com) on mlx5_0 port 1 fabnum 0 index 0 cookie 79 RDMA send error IBV_WC_RETRY_EXC_ERR
行829  2026-11-13_09:04:45.662+0800: [E] VERBS RDMA closed connection to 10.252.0.25 (gpfs05.inspur.com) on mlx5_0 port 1 fabnum 0 index 9 cookie 72 RDMA send error IBV_WC_RETRY_EXC_ERR
行832  2026-11-13_09:05:15.830+0800: [I] Non-quorum node: lease is overdue. Probing cluster ece_cluster.inspur.com
行833  2026-11-13_09:05:25.641+0800: [D] Failed to get a response while probing quorum node 10.252.0.21 (gpfs01.inspur.com): error 78
行867  2026-11-13_09:06:18.640+0800: [E] Unable to contact any quorum nodes during cluster probe.
行868  2026-11-13_09:06:18.640+0800: [E] Lost membership in cluster ece_cluster.inspur.com. Unmounting file systems.
行938  2026-11-13_09:06:25.471+0800: [N] Remounted gpfs
```

同一文件行853、856、857、863、866还有其他 quorum 节点 `error 78`，行862有 09:06:07 对 gpfs05 的新一次 `IBV_WC_RETRY_EXC_ERR`。

受影响命令：`/opt/conda/bin/python scripts/motion_pressure_no_context.py <旧压力目录> <新输出目录>`；容器 UID 20240803，PID/PGID 87916。脚本绝对路径：`/huangxian/cds/exp_lite_motion_correspondence/scripts/motion_pressure_no_context.py`。输出根为 `/huangxian/cds/exp_lite_motion_correspondence/runs/motion_correspondence_20261104/pressure_no_context_20261113/`，仅有 `launch.json`；同级 `pressure_no_context_20261113.log` 为空，没有 `evidence.json` 或 `complete.json`。宿主对应 `/gpfs/home/huangxian/cds/exp_lite_motion_correspondence/...`。没有可用 Python traceback，具体 open/read/write/rename 调用位置无法定位；不得把命令启动写成它造成存储故障。

## 同类历史事件

### 2026-11-12 监督臂

同一 node09 日志文件：

```text
行317  2026-11-12_19:24:41.057+0800: [E] VERBS RDMA closed connection to 10.252.0.24 (gpfs04.inspur.com) on mlx5_0 port 1 fabnum 0 index 13 cookie 27 RDMA send error IBV_WC_RETRY_EXC_ERR
行357  2026-11-12_19:26:15.545+0800: [E] VERBS RDMA closed connection to 10.252.0.25 (gpfs05.inspur.com) on mlx5_0 port 1 fabnum 0 index 1 cookie 20 RDMA send error IBV_WC_RETRY_EXC_ERR
行360  2026-11-12_19:26:19.644+0800: [E] Lost membership in cluster ece_cluster.inspur.com. Unmounting file systems.
行437  2026-11-12_19:26:28.298+0800: [N] Remounted gpfs
```

应用状态文件（宿主绝对路径）：`/gpfs/home/huangxian/cds/exp_lite_motion_correspondence/runs/motion_correspondence_20261104/paired_supervision_20261105/recovery_20261105/recovery_epoch10_20261105/supervised/status.json`，第4行原文：

```text
"error": "OSError(116, 'Stale file handle')",
```

对应 `supervised/training.log` 末尾停在 `epoch=10`，没有 traceback，因而具体 I/O 操作未定位。其轮末 checkpoint 后来恢复完成，旧失败记录和 checkpoint 均保留。

### 2026-11-05 两次训练中断

node09 历史文件：`/var/adm/ras/mmfs.log.2026.11.04.00.34.16.node09`：

```text
行2467  2026-11-05_10:45:53.603+0800: [E] VERBS RDMA closed connection to 10.252.0.24 (gpfs04.inspur.com) on mlx5_0 port 1 fabnum 0 index 2 cookie 233 RDMA send error IBV_WC_RETRY_EXC_ERR
行2509  2026-11-05_10:47:36.830+0800: [E] Lost membership in cluster ece_cluster.inspur.com. Unmounting file systems.
行2578  2026-11-05_10:47:52.825+0800: [N] Remounted gpfs
行2599  2026-11-05_11:44:55.903+0800: [E] VERBS RDMA closed connection to 10.252.0.26 (gpfs06.inspur.com) on mlx5_0 port 1 fabnum 0 index 0 cookie 239 RDMA send error IBV_WC_RETRY_EXC_ERR
行2635  2026-11-05_11:46:29.825+0800: [E] Lost membership in cluster ece_cluster.inspur.com. Unmounting file systems.
行2636  2026-11-05_11:46:29.825+0800: [X] Recovery Log I/O failed, unmounting file system gpfs
行2713  2026-11-05_11:46:37.522+0800: [N] Remounted gpfs
```

原训练事故记录：`/gpfs/home/huangxian/cds/exp_lite_motion_correspondence/runs/motion_correspondence_20261104/paired_supervision_20261105/interruption_20261105.json`。该文件第29行记录训练/控制日志无 traceback，第33行记录独立 CPU pytest 曾出现 stale file handle；不能证明该单次 pytest 异常就是训练进程的直接退出异常。

## 请求 IT 排查

请围绕上述时间段检查 node09 `mlx5_0` RDMA、相关交换机/链路、`gpfs04`/`gpfs05` 及 quorum 节点服务端日志和集群心跳/lease；确认是否同时影响其他节点，并提供根因、修复和持续稳定性验证。单次重新挂载或短时间读写成功无法证明间歇性故障已消除。没有权限读取完整系统 journal、执行 `mmhealth` 或 `mmgetstate`，请管理员补查。
