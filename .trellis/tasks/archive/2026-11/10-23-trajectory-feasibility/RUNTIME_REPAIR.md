# 异常检测开销修复与续训记录

2026-10-23。用户在阅读[RUNTIME_AUDIT.md](RUNTIME_AUDIT.md)后要求“修复这个问题”。
本次只处理两组现有实验的运行效率和必要的checkpoint恢复；未增加实验组，
不改模型前向、监督、数据、seed、batch、精度、学习率或27轮训练预算。

## 当前状态

两组均已恢复并通过状态、数据顺序、更新和吞吐核验。两组继续后台训练；旧训练
进程及两个一次性控制器均已退出。20:10–20:11 CST核查时，沿线组的训练事件
已到step1859、epoch1；固定组已到step8099、epoch5，均为从0开始的编号。
本轮修复完成，不等待27轮结束，不进行额外实验或test评价。

| 训练阶段采样 | 沿线读取 GPU4 | 固定频率 GPU5 |
|---|---:|---:|
| 修复前中位秒/步 | 7.462 | 4.954 |
| 修复前平均GPU利用率 | 0.83% | 0.77% |
| 修复后中位秒/步 | 0.2663 | 0.2632 |
| 修复后平均GPU利用率 | 53.60% | 54.67% |
| 新PID / PGID | 2932796 | 2928555 |

采样各约39秒、30次；秒/步由TensorBoard事件wall_time与step差计算，包含训练
步之间的等待，不等同于纯GPU kernel时间。固定组修复后窗口为step1607–1747
附近，GPU利用率范围21–65%；沿线组窗口到step1859，范围17–70%。沿线约28.0倍、
固定约18.8倍的吞吐改善是这个运行修复的实测结果，
不是检测精度收益。两组新配置均关闭全程 `detect_anomaly`，保留启动时loss/
梯度有限性和参数更新检查。validation的单worker耗时另属正常训练流程，本次
没有更改worker数或为追求利用率而改batch。

## 最小代码与固定版本

- `config/train_v4_mainline.yaml`和既有准备脚本显式设定
  `trainer.detect_anomaly=false`，避免继续继承通用调试配置。
- 既有 `scripts/trajectory_readout_train.py`增加显式 `--resume-attempt` 入口，
  校验冻结源码、配置、checkpoint、旧进程退出和数据manifest，使用原有
  `src.train.train → trainer.fit(ckpt_path=...)`。恢复不是仅加载模型权重。
- 既有 `ReadoutRunAudit`核对恢复的完整模型、AdamW、StepLR、AMP scaler，
  检查epoch/global step，并在恢复后的前32批记录有限性、实际更新和步时。
  后续checkpoint也保存Python/NumPy/Torch/CUDA RNG，补齐后续恢复证据。
- `tests/test_readout_resume.py`覆盖真实Lightning的epoch边界恢复，以及缺失
  RNG时必须显式声明已验证协议的失败边界。

相对旧冻结source，只有上述4个文件变化；没有模型/数据/loss实现变化。
346个文件的新冻结副本在 `readout_training/runtime_repair/source/`，SHA256：
`9cbb708d2592f8c092b0a2250e326d79553173fffdb18a5eb74e9d49714f6976`。
旧source（`cca1f966...`）、旧protocol和resolved config保持不动；恢复配置另存
`runtime_repair/<arm>/resolved_config.yaml`，准确差异和父版本见
`recovery_protocol.json`、`source_manifest.json`、`recovery.patch`。
未commit/push。

## 恢复边界与已保存的进度

两组均保留首轮完整checkpoint：epoch0、global step1350、5400条样本。
仅对原PID/PGID与命令、UID、进程起始tick匹配的进程组，在checkpoint完整且
epoch顺序文件出现后暂停。复制并校验checkpoint后，再向该主进程发送SIGTERM
并恢复组执行以完成退出；确认整个旧组退出且对应GPU空闲后，才启动一次续训。
不对其他进程发信号，不重建容器，不注入运行中Python，不更改NFS挂载。

固定组原PID2917391，保留checkpoint SHA256：
`67431bd9c1feaf23af2488429bc64f116c8ab8fd6e9a378660ba79901051248f`。
沿线组原PID2917390，保留checkpoint SHA256：
`0117d0a9423169df0348b486e907eef3231a8a817e5ba623e3df11ee904e0998`。
两组首轮5400条的顺序哈希完全一致。沿线暂停前最新日志step1347，尚无已记录的
第二轮训练点；不能由此推断暂停瞬间绝对没有未记录尾步。
暂停前最新日志step1399，高于保存点1350，因此第二轮尚未保存的尾段发生回滚；
不能宣称所有已算batch都被保留，也不能宣称零额外计算成本。原事件和文字日志
完整保留，停止前事件见 `pre_recovery_events.json`。原启动检查/fit配置/状态先
归档到该组的 `runtime_repair/<arm>/archive/`，再更新原运行目录的实时指针。

保持原TensorBoard version0和checkpoint目录，以恢复ModelCheckpoint的best
监控状态；`purge_step=1350`仅清理合并显示中的失效尾段，原event文件未删除。
正式最终预算仍为27轮、36450个优化步骤；修复前丢弃的计算和等待另计运行成本。
新wrapper只有在最终checkpoint达到epoch26/step36450时才声明training_complete。
没有自动阈值校准、test评价、重复启动或失败重试。

## 随机性和数据接续证据

旧checkpoint包含模型、optimizer、scheduler、scaler和loop进度，但未保存
全局RNG状态。本次没有把重新seed伪装成恢复了旧RNG，而是验证了当前明确配置
下的例外：

1. 两组A2训练输入256帧等于crop长度，当前路径没有随机裁剪或有效dropout。
   用冻结模型与真实v4样本做完整尺寸CPU前向/反向，Torch/Python/NumPy全局
   RNG前后不变，模型参数/buffer也不变；没有optimizer step。
2. v4生成器使用按样本/epoch定义的局部随机流。选定C/H0样本在两套不同全局
   RNG下，输入、标签和valid逐位相同；生成过程也不消耗全局RNG。
3. 当前单卡DDP的DistributedSampler由seed42+epoch决定顺序。重建首轮5400条
   descriptor顺序，哈希与已保存实测顺序完全一致：
   `acef1fbd4d728c80a6c5d0eb8a7e19aaff94dfc3beb52c3c0574fd9800c1a408`。
   下一轮预期顺序哈希为
   `5b18661a5f755e17c003c8ac283c39ccebdf2e9d7e4accae58ec10a01ec77b71`；
   两组恢复后前32批顺序均核对一致，首批输入/标签/valid哈希均为
   `7cbdfa76debfad63e5c5dc9049105e6ec76151a436e8445ce9184aebdf98a860`。
   固定组完整第二轮5400条顺序也已核对一致，新checkpoint到epoch1/step2700
   并含RNG状态，checkpoint回调目录保持原路径。沿线后续完整轮仍由原审计记录，
   不为本次启动核验额外等待。

这些结论仅适用于此冻结A2/v4配置，不能推广到含dropout、随机crop或其他loader
的训练。没有额外运行一个不中断的GPU副本作逐步数值比较。CPU边界回归测试
则确认了连续3轮与1轮+恢复2轮的权重、AdamW状态、StepLR状态及数据顺序逐位
相同，并覆盖下一次恢复使用新RNG字段。5项针对性测试通过；不重复跑原有机制
实验或全部测试。

## 运行与产物

运行根：`runs/trajectory_feasibility_20261023/readout_training/`。

- 原目录 `<arm>/status.json` 是活跃训练状态；`startup.json`、
  `resume_verified.json`记录新PID的启动/恢复检查。
- `runtime_repair/<arm>/`保存恢复checkpoint、独立training.log、launch/config/
  checkpoint身份、pause/stop证据和性能窗口。该目录status是wrapper的起止
  状态，训练中的实时状态以原目录为准。
- `runtime_repair/rng_data_contract.json`、`resume_tests.log`、`recovery.patch`
  保存数据/RNG边界、测试和最小变更；CPU测试checkpoint保存在
  `runtime_repair/test_artifacts/`，与正式checkpoint目录分离。
- CPU暂停控制器PID2926677；沿线一次性续训控制器PID2929464。二者都仅服务
  本次已授权修复，现已成功退出，无循环重训或后续实验队列。
- `runtime_repair/final_verification.json`确认两个旧PID消失、新PID/cwd/解释器
  正确、原345个文件未改、新346个文件哈希一致；实际fit配置与各自恢复配置一致。
  相对原配置只有异常检测、恢复路径/标志、恢复审计和连续logger身份字段改变。

固定组命令为hx4指定解释器运行冻结副本
`source/scripts/trajectory_readout_train.py --resume-attempt <runtime_repair>/fixed`，
GPU5、独立MASTER_PORT54349、seed42、原AMP/batch4/12workers。沿线组采用同一
冻结源码和相同修复方式，GPU4、PID2932796、MASTER_PORT44761。
5项针对性测试、3个Python文件编译及diff检查通过；没有重跑已完成的机制实验。
