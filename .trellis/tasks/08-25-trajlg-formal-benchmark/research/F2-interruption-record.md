# F2 中断记录（2026-08-26，用户指令"停止所有训练"）

## 处置

按用户直接指令终止全部六个正式训练。宿主侧后台任务随会话重置失效，
容器内进程经 SIGTERM 终止并核实：exp_lite 训练进程数为 0，
GPU0–4 显存完全释放；GPU5 残余显存与 GPU6/7 占用属宿主上其他用户作业，
与本实验无关（未触碰）。

## 各 run 中断点（精确现场）

| Run | 中断时进度 | 所处阶段 | 保留的 checkpoint |
|---|---|---|---|
| P4_A2_seed6 | epoch 16/27 | mixed[-28,-19]（第 2 轮） | last.ckpt + best_robust(e15,0.5108)/best_combined/best_anchor |
| P4_A3_seed6 | epoch 13/27 | snr_-28 第 1 轮 | 同结构四件套 |
| P4_A2_seed42 | epoch 16/27 | mixed 第 2 轮 | best_robust(e11,0.5075)/best_anchor(e5,0.6588) 等 |
| P4_A3_seed42 | epoch 13/27 | snr_-28 第 1 轮 | best_combined(e7,0.5406) 等 |
| P4_A2_seed7777 | epoch 16/27 | mixed 第 2 轮 | best_robust(e15,0.5034) 等 |
| P4_A3_seed7777 | epoch 13/27 | snr_-28 第 1 轮 | best_anchor(e2,0.6470) 等 |

目录结构与 audit/run_config/launch.log 均未改动，可完整审计。

## 对协议的影响

P4 正式 cohort **未完成**（27 epochs 只跑到 12–16）。按预注册规则：

- 中断点的 last.ckpt 不构成 P4 严格终点，**不能**用于 Gate F3 判定；
- best_* checkpoint 由训练期旧指标选出且人口不完整，同样不具备正式效力；
- 本轮已消耗的训练产出仅作为过程观察保留，不得写入任何正式结论。

## 后续选项（待用户决定，未执行任何一个）

1. **同身份续训**：从各 run 的 last.ckpt resume（课程回调按恢复的
   current_epoch 续接正确阶段，optimizer 状态在 ckpt 内），补完剩余
   11–14 epochs 后 P4 身份仍可视为完整——需在 research 中登记该决定；
2. **重定义 cohort**：按 rollback 政策把本次记为 incident，
   以新 run 目录重新定义并重跑；
3. **放弃正式 cohort**：保留工件，任务回退到相应阶段。

在用户给出选择前，不做任何评估、汇总或结论性文档更新。
