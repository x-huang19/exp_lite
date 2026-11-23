# 近期工作分析证据包

2026-10-26，用户明确要求“提交并推送远程，包括可必要分析的缓存”。本目录是
对此请求的有限归档例外，覆盖仓库通常不提交缓存的规则；没有放开整个runs目录。

35个分片合计35,987,747字节（约34.3 MiB），组成一个ZIP。分片、完整ZIP和内部
200个文件的SHA256/字节数均在manifest.json。原始运行目录保持原样。

包括：

- along/fixed已完成训练的状态、resolved config、checkpoint身份与冻结阈值；
  validation/test/legacy指标、逐场景结果、核心结果表及失败图。
- validation机制核查、选择偏差、去均值负结果、原谱→L3、A对照拆分和A/D查询
  重放的协议、结果、校验和图；原谱/响应绘图缓存analysis_cache.pt。
- p15/p20已选择的原预测batch（含输入、GT、valid mask和metadata）、去均值
  重放输出缓存；没有重新生成任何仿真或前向。
- sampled_vectors.npz及其JSON索引：214条原位置配置，包括183条原路径记录和
  31条A/D查询重放。保存原采样点未归一化float32通道×五频点向量，无降精度；
  新增坐标数0。导出时原分数复现误差0。旧entry的57条记录未重复导出，其原谱
  与确定性入口定义仍保留；没有谎称保存了全部240条向量。

不包括完整checkpoint/optimizer、7.4GB全部预测缓存、四批各205MB全部中间特征、
训练日志/临时环境或实测录音。该包可以复核现有评分、响应及选定失败例；
**不能在任意新坐标重新读取完整神经特征，也不能重新运行模型/decoder干预。**
这类工作仍需原durable runs目录和原checkpoint，且不由本次交付自动授权。

从仓库根目录校验（不加载模型或pickle，仅NumPy和标准库）：

```bash
/workplace/conda/bin/python scripts/trajectory_evidence_verify.py
```

恢复到新的空目录：

```bash
/workplace/conda/bin/python scripts/trajectory_evidence_verify.py \
  --restore runs/restored-trajectory-evidence-20261026
```

脚本先逐项验哈希，再以独立float64归一化/内积核对214条记录；恢复拒绝覆盖
现有文件。ZIP内保留原仓库相对路径。历史协议中的绝对路径与哈希不改写；
换主机应按manifest映射相对路径读取，不要为迁就旧路径伪造原始身份校验。
恢复不是训练/模型重放命令，不应重新启动旧脚本的训练入口。

结果解释、验证范围和停止决定见
[DELIVERY.md](../../.trellis/tasks/archive/2026-11/10-23-trajectory-feasibility/DELIVERY.md)。
