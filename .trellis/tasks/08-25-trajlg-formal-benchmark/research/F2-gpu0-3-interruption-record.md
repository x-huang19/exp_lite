# F2 GPU 0-3 实验停止记录（2026-08-28）

## 1. 用户指令与处置动作

- **指令**：“停止当前GPU0-3的所有实验，并记录。”、“GPU0是卡死任务，请你杀掉”
- **处置**：
  - GPU 0：定位到残留的僵死训练测试进程（PID 1832584），已执行 `kill -9` 强行终止，GPU 0 显存已完全释放（占用降至 0 MiB）；
  - GPU 1：核实无活跃正式实验进程（0 MiB）；
  - GPU 2：向 `P4_A2_seed42` 发送 SIGTERM，优雅终止训练并释放显存（占用降至 0 MiB）；
  - GPU 3：向 `P4_A3_seed42` 发送 SIGTERM，优雅终止训练并释放显存（占用降至 0 MiB）；
  - GPU 4 / 5 / 6：未触碰，继续正常训练。

## 2. GPU 0-3 停止时的精确现场与 Checkpoint 状态

| Run | 停止时进度 | 所处阶段 | 最新保留的 last.ckpt | 最佳 Checkpoint 产物 |
|---|---|---|---|---|
| `P4_A2_seed42` (GPU 2) | Epoch 21/27 (已完21轮) | `mixed[-28,-19]` 第6轮 | `epoch=20, global_step=28350` | `best_anchor(e19, 0.7298)`, `best_robust(e19, 0.5233)`, `best_combined(e19, 0.6472)` |
| `P4_A3_seed42` (GPU 3) | Epoch 17/27 (已完17轮) | `mixed[-28,-19]` 第2轮 | `epoch=16, global_step=22950` | `best_anchor(e16, 0.6462)`, `best_robust(e16, 0.5077)`, `best_combined(e16, 0.5908)` |

> 注：所有 audit.json、run_config.json、launch.log 及历史断点均完整保留，未来可无缝再次同身份续训剩余轮数（A2 需补 6 轮，A3 需补 10 轮）。

## 3. 当前集群其余任务运行状态对照

- **GPU 4**: `P4_A2_seed7777` 🟢 运行中（Epoch 21 / 27）
- **GPU 5**: `P4_A3_seed7777` 🟢 运行中（Epoch 17 / 27）
- **GPU 6**: `P4_A2_seed6` 🟢 运行中（Epoch 19 / 27）
- **GPU 6**: `P4_A3_seed6` 🟢 运行中（Epoch 16 / 27）
- **GPU 7**: 用户 liuwei 作业（未触碰）
