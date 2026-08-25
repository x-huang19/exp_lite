# P1 运行事故记录 — B0 首次发射走错训练管线（2026-08-25）

## 现象

四行并行发射后，A1 约 80 分钟正常完成（5 轮，best_anchor=0.5020），
而 B0 停留在"Epoch 0"且出现 version_0/version_1 两个日志目录、
每轮步数 1650（A 族为 2250）。

## 根因

`src/train.py` 的 `_uses_new_bi_eg_curriculum` 只对 BiEGTrajLGNet 返回 True；
B0（BiEGPGLGNetLite）因此落入旧的 per-SNR 多阶段循环：
重建 Trainer、自行覆盖 max_epochs（5×5+35+50 轮）、并切换到
PhysicsHardSampleController/simulate_data_v2 的不同数据管线。
这与协议要求的"共享 Trainer 生命周期与数据管线"直接冲突。

## 处置

1. 终止旧 B0 进程与后台任务（GPU0 释放确认）。
2. 修改判定函数：BiEGPGLGNetLite 与 BiEGTrajLGNet 共享连续课程路径
   （build_trainer 本就为两个家族挂同一 NewSimulationCurriculumCallback）。
3. 单元验证：两个 BiEG 目标 → True；FreqLineNetV3 / 缺 new_data_root → False。
4. 清除错误运行的 lightning_logs，保留 audit.json/run_config.json 与
   事故日志 launch.aborted-legacy-loop.log，重新发射（bash-5，GPU0）。
5. 重发后核对：2250 步/轮 ✓、v_num=0 ✓、损失曲线与 A 族同起点 ✓。

## 影响

- A1/A2/A4 不受影响（本就走正确路径）。
- B0 时间线推迟约 1.5 小时，但与其他三行保持严格可比。
- 教训：多入口调度分支必须在 preflight 用"步数/版本目录数"等可观测
  特征做一次冒烟核对，不能只看进程存活。
