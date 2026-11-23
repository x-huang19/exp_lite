# 在线母场景第 0 轮验收

## 实现与配额

在线模式对训练集启用，验证和测试继续读此前冻结的母场景。B/C 的新配置同时指定冻结数据根和在线训练根。主进程按 epoch 生成该轮母场景，独立 CPU 进程按母场景验收，完整轮次通过后再发布到本地缓存。锁和原子目录发布让两个训练臂复用同一份已验收数据。每个条件先渲染 384 秒波形，再从相同渲染结果取 0 和 128 秒开始的两个 256 秒窗。显式以 epoch 索引查找缓存，避免 worker 使用陈旧状态。采样器用独立随机流决定批次顺序，与模型初始化、worker 调度无关。

在线方案预留 54 轮、每轮 720 个母场景槽位、每槽 48 个候选。共 1,866,240 个候选种子，无重复且与冻结三 split 的候选种子、已枚举的上一训练和独立集以及两批开发种子隔离。噪声种子取对应场景种子加 503，使用相同的隔离关系。第 0 轮已渲染，后续 53 轮只验证了配方与种子隔离。各轮请求按 12 个 SNR×功率差×间距格分配，每格 60 个母场景，其中白噪/有色/非平稳分别为 30/15/15，早中晚位置各 20 个。每格另外为 45 个母场景渲染同母纯背景。

| 实际第 0 轮窗口 | 白噪 | 有色 | 非平稳 | 合计 |
|---|---:|---:|---:|---:|
| 孤立 | 720 | 360 | 360 | 1440 |
| 近邻 | 720 | 360 | 360 | 1440 |
| 远邻 | 720 | 360 | 360 | 1440 |
| 纯背景 | 540 | 270 | 270 | 1080 |
| 合计 | 2700 | 1350 | 1350 | 5400 |

## 验收结果

- 720 个母场景均通过，2218 次候选尝试。干净谱的弱段可分辨帧比例最低 90.0%。每个母场景的三种核心条件使用相同背景及基础线波形，纯背景条件为同一个背景的全负标签。
- 第一尝试中发现频率元数据在整数频率边界向上舍入，导致用保存轨迹重建一个标签时偏一格。最终接受规则把这种情况记为候选拒绝，全部记录 14 次；按相同槽位约束取下一种子。第一尝试的 31 个已完整审计母场景经逐文件 SHA256 校验后复用。首个失败日志与未完成数据均保留。
- 白噪、有色、非平稳在弱平台的局部 1 Hz SNR 最大误差分别 8.76e−6、9.54e−6、1.38e−5 dB。按独立波形重新计算窗谱及重叠波形、频谱、标签、掩膜、轨迹与幅度的最大误差均为 0。窗边界原始相邻采样最大包络变化为 5.86e−5 dB。两个训练加载器均成功复核全部 2700 对实际加载的重叠窗。
- 两臂分别读取 270 个 batch、5400 窗。样本顺序 SHA256 共同为 `122fc7e804be8d131c505d622abdaf16fdd6748b277d5266b2056caa31587423`，输入/标签/有效掩膜的整体 SHA256 共同为 `3249d416ea51f0d31938b899b3492610a5fbf6363fbe7df1ca2340cb3fcde332`。原冻结请求、实现和验收记录哈希匹配。

| 供数阶段 | 实测 |
|---|---|
| 12 worker 生成、筛选并发布 | 140.07 秒，折合 38.6 窗/秒。含 31 个复用母场景 |
| 8 worker B 从本地缓存完整读取并审计 | 17.60 秒，306.8 窗/秒，稳态 batch 等待中位 1.45 ms，P95 243 ms |
| 8 worker C 从本地缓存完整读取并审计 | 16.64 秒，324.5 窗/秒，稳态 batch 等待中位 1.46 ms，P95 241 ms |

生成与读取分别测量，未做 GPU 前向，B/C 的读取差由两次 CPU 测量产生。当前实现支持从就绪缓存直接读或按需同步生成；正式训练前可通过同一个 producer 在当前轮期间预生成下一轮并复查并发吞吐。未在本轮执行自动跨轮预取。

## 复现与位置

生成于 podID4 的本地 overlay，以 root 并禁用 CUDA。当前在线根为 `/tmp/el_motion_continuity_online_v2`。新配置位于 `runs/motion_correspondence_20261104/continuity_online_matched_20261118/{B,C}`。计划、压缩前的 uint32 候选池、实现清单、配置、源代码和日志校验归档在 `runs/motion_correspondence_20261104/continuity_online_epoch00_20261118`。批量母场景数据留在本地。没有启动正式训练、GPU 预热或修改冻结验证与测试。

使用归档源码、参考配置及同一运行环境，以下命令给出从头生成一个新缓存和数据验收的入口。已发布的根可直接复用，不重复生成。

```bash
cd /huangxian/cds/exp_lite_motion_correspondence
test "$(id -u)" = 0
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=runs/motion_correspondence_20261104
root=/tmp/el_motion_online_replay
protocol="$study/continuity_online_replay"
/opt/conda/bin/python -m scripts.motion_continuity_online init "$root" "$study/continuity_data_audit_20261118/formal"
/opt/conda/bin/python -m scripts.motion_continuity_online produce "$root" 0 --workers 12
/opt/conda/bin/python scripts/motion_continuity_train.py prepare /tmp/el_motion_continuity_formal /tmp/el_motion_online_replay_cfg "$protocol" --online-root "$root"
/opt/conda/bin/python scripts/motion_continuity_online_accept.py "$protocol" "$root/epoch00_acceptance.json"
```
