# 2026-10-23 运行效率核查

结论：两组训练持续推进，当前核对到的配置、版本和数据对照关系符合协议，
但运行效率异常。主要证据指向全程启用的 autograd 异常检测在 NFS 源码路径上
反复提取调用栈、查询文件元数据，造成 CPU/RPC 等待。不能把当前 GPU 利用率
或两组耗时差直接作为沿线读取的固有计算成本。

本轮没有停止、重启、重发训练，也没有修改在跑进程的配置、模型或冻结源码。
唯一额外计算是隔离进程中一个很小的 CPU 相关模块前向/反向，无 optimizer、
无数据集访问、无 CUDA，不属于新增训练或检测性能实验。

## 实际进度和资源

下表为 18:58:43–46 CST 的最新已写入 TensorBoard 记录；step 从 0 开始。
每轮 5400 条、batch4，即 1350 个 batch。进度取事件内容，不取文件修改时间。

| 项目 | along / GPU4 | fixed / GPU5 |
|---|---:|---:|
| hx4 主进程 PID / PGID | 2917390 | 2917391 |
| epoch（从0开始） | 0 | 0 |
| 最新记录 step | 763 | 1147 |
| 最近30个日志间隔的中位秒/步 | 7.462 | 4.954 |
| 39.2秒窗口内GPU平均利用率（30次） | 0.83% | 0.77% |
| 同窗口GPU利用率范围 | 0–3% | 0–2% |
| 主线程 `rpc_wait_bit_killable` 采样次数 | 19/30 | 17/30 |
| 主进程CPU占用（100%=一个核） | 34.82% | 36.33% |
| 12个加载worker合计CPU占用 | 10.18% | 14.06% |
| 最新 `tra_loss` | 0.040252 | 0.032676 |
| 已记录loss均有限 | 是 | 是 |

两组步数不同，表中loss不能直接比较优劣。第一次读取为step731/1103，后续到
763/1147，证实仍在推进。GPU常驻显存5524/5320MiB，没有观察到OOM或GPU
争用；worker多数在等待队列，当前证据不支持将主瓶颈归因于仿真worker不足。
该窗口还在训练epoch0，不能把启动日志的validation单worker提示当成当前原因。

`startup.json`只更新前32步，`status.json=training`也不是进度心跳；文字进度条
被显式关闭。因此本次直接读取TensorBoard step、wall_time和标量序列。两组尚未
完成首轮，按现有epoch保存策略还没有last.ckpt和epoch数据顺序清单，不能据此
判定训练停止。按当前吞吐线性外推，27轮纯训练约75.6/50.2小时，验证还需额外
时间；这是异常运行状态的量级估计，不是完成时间承诺。

## 原因证据与边界

1. 两组 `config_at_fit.yaml` 与各自冻结的resolved config内容完全一致，均设置
   `trainer.detect_anomaly: true`，继承自`config/trainer/trainer.yaml:42`。
   安装的Lightning2.0.9在
   `trainer/trainer.py:1022`以该值包裹训练；不是一个未使用的配置项。
2. 冻结源码位于 `/data/gpfs/huangxian/.../readout_training/source`。挂载信息确认
   `/data/gpfs/huangxian`为NFS4；`/workplace`为本地ext4。PyTorch2.0.1的
   `torch/fx/traceback.py:35`调用Python3.9 traceback，后者通过
   `linecache.checkcache`对栈内源码文件调用 `os.stat`。
3. 隔离CPU复现使用冻结源码的 `TrajectoryCorrelation`，输入[1,8,16,32]，
   原4个lag和7个offset，同一实例/输入，无optimizer。关闭/开启异常检测的
   前向+反向分别为0.00949/0.52511秒；开启时1006次stat耗时0.45141秒。
   其中冻结相关模块243次查询耗时0.26149秒，探针自身的NFS源码247次查询
   耗时0.18424秒；本地Torch源码查询时间很小。输出loss及所有参数梯度逐位
   一致。profile明确显示 `format_stack → extract_stack → checkcache → stat`。
4. 活跃训练主线程大量RPC等待、GPU空闲，与上述机制相符。候选循环越多，
   需要记录栈的autograd操作也越多，故调试开销会污染along/fixed成本对比。

容器的ptrace权限不允许读取活跃主进程Python/内核栈；没有更改权限或注入代码。
因此“stat占85.96%”“约55倍”仅是上述小CPU复现的测量，**不是**完整训练的
耗时占比或关闭后的预计提速。现有证据定位了异常检测与NFS元数据访问这一
明确开销来源，但没有测定它在完整训练中的精确比例，也未排除次要同步开销。

## 实验是否按计划执行

- 执行器仍为hx4 `/workplace/conda/bin/python3.9`，cwd仍为冻结source；两组
  分别CUDA_VISIBLE_DEVICES=4/5、独立端口、单卡rank0/world1，seed42。
- 345个冻结源码/配置/测试文件逐项哈希全部一致；两个resolved config哈希
  均匹配protocol；fit时实际配置也分别完全一致。无需重新解释为新版本实验。
- 两组前32批sample_id顺序一致；首批输入/标签/valid哈希复用启动时的逐位证据。
  191个共同日志step的SNR、背景功率、线数量、H0比例、valid比例、epoch和LR
  均完全一致。这是已执行前缀的核查；全轮顺序哈希需等待epoch结束，不冒充
  已完成全程核验。
- 两组仍为固定compact_motion_v1、27轮、原loss/主干/融合、相同时间跨度；
  唯一已声明的模型差异是频率候选集合及对应必要头部。没有额外no-corr任务。
- 仍未进入最终validation阈值校准或test评价；当前loss/残差诊断不证明主假设。

## 下一步边界

最小运行修正是两组统一关闭全程异常检测，保留已有启动的finite/参数更新审计，
不改seed、数据、训练预算、精度、batch、loss或模型。只改磁盘YAML不会改变
已经构造的Trainer；本轮没有这样制造“已修复”的假象。

现有两组没有可恢复的epoch checkpoint，不能现在声称可以无损切换。原用户
明确禁止擅自终止训练，所以保留运行。如后续授权应用修正，先核对实际checkpoint
和恢复接口，再执行一致的暂停/恢复计划；不能只改一组，或重新随机初始化。
当前运行器没有完整resume入口，启动审计也要求初始权重哈希；恢复还必须显式
处理该审计、optimizer/scaler、global step、课程/数据epoch与RNG状态，先做
边界检查，不能简单重发旧命令。修正后的整步吞吐尚未实测。

## 可复查产物

以下均在 `runs/trajectory_feasibility_20261023/readout_training/runtime_audit_20261023/`：

- `events_before.json`：首次事件读取及近期步时。
- `sample_window.json`：30次GPU/主进程/worker状态原始采样，含CPU时钟tick。
- `execution_check.json`：配置/源码/进程身份、后续进度、共同日志metadata对照。
- `anomaly_cpu_probe.py` / `.log` / `.json` / `anomaly_{False,True}.pstats`：
  隔离复现的完整命令对象、数值及Python profile。运行命令使用hx4指定解释器，
  `CUDA_VISIBLE_DEVICES=""`，OMP/MKL=1；不需也不得启动新的formal训练来复查此表。

本轮交付仅为运行诊断及记录更新。原启动检查正确证明了参数更新、有限loss和
身份一致，但未验证稳态吞吐；不能将原“正常启动”扩大为“训练效率正常”。
