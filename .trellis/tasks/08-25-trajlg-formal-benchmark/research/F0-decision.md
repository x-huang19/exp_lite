# F0 门禁判定记录（2026-08-26）

## 输入

- `last-checkpoint-table.md` / `last-checkpoint-results.json`（本目录）；
- 历史筛查表（未改动）：`../../08-25-trajlg-structure-screening/research/P1_endpoint_table.md`、`P1_decision.md`、`handoff-manifest.md`。

## Gate F0 逐条核对（冻结规则原文）

1. **`A3−A2` 是否仍具正向价值？**
   是。best_anchor +7.53 点，严格 last-epoch +4.18 点。两个端点方向一致，
   且 A3−A2 的 H0 无恶化（−0.33 点）。checkpoint selection 未影响该核心排序。
2. **`A4−A3 ≤ 0` 的停止结论是否发生明显反转并影响最终 survivor？**
   **数值上反转**：严格 last-epoch 下 A4−A3 = **+5.34** 点（best_anchor 为 −0.81），
   robust 同向 +4.96 点。按 formal-benchmark implement.md F0.3 与父任务
   implement.md 关键门禁 1 的字面定义，触发"暂停并重选 survivor"条件。

## 反转的性质判定（基于已有工件，无新增训练）

A4 在严格终点的 Exact F1 优势是**真实但伴随安全护栏崩溃的过检行为**：

- H0 sample FAR：8.33% (best_anchor, e3) → **72.83%** (last_epoch, e5)；
  any-detection 计数 50→437/600；mean max-prob 0.61；
  precision 由 0.5037 降至 0.4547，recall 升至 0.8110——增益来自无差别过检。
- 对照组：同终点下 A3 H0 FAR 8.33%、B0 7.50%、A2 8.67% 均正常；A1 也出现同类
  漂移（74.5%），说明这是部分 rung 在固定 −20 dB 课程后期的发散模式，而
  Memory+Restore-L3（A3）恰好抑制了它。
- 训练期 TensorBoard 显示 A4 终点 anchor 保持、robust 上升，即训练动态本身
  真实，不是评估伪影；但训练面板不监控 H0，旧 best_anchor 选择机制对此盲视。

## Survivor 重选（仅在现有候选 A2/A3/A4 内，应用 P1 冻结判据）

P1_decision.md 冻结的 continue 判据 = 主终点正增量 ∧ 子集不劣化 ∧
H0 无明确恶化 ∧ 机制方向一致。逐候选套用严格 last-epoch 数据：

| 候选 | 主终点 | H0 护栏 | 判定 |
|---|---|---|---|
| A2 | 0.4875 | 8.67% ✓ | 合格但主终点低于 A3 |
| **A3** | 0.5293 | 8.33% ✓ | **合格且主终点最高** |
| A4 | 0.5827 | **72.83% ✗** | 不合格（护栏崩溃） |

**重选结论：survivor 维持 A3**——但保留 A4 的理由必须改写：

> 旧表述（P1 表面证据）：Restore-L2 无增益（Δ=−0.8），故停止。
> 新表述（双端点证据）：Restore-L2 在 checkpoint-selection 端点下看似无增益、
> 在严格统一终点下虽提高主终点，但在纯噪人口上发生灾难性误报漂移
> （FAR +64.5 点），违反预注册 H0 护栏，故不予晋升；同时提示
> 全局回写到更细尺度存在过检不稳定风险，进一步支持最小结构 A3。

## 处置

**人工确认（2026-08-26）**：
1. ✅ 接受 survivor=A3 维持不变，A4 排除理由改写为"H0 护栏失效 + 终点不稳定"；
2. ✅ 正式矩阵维持仅 A2/A3 × seeds[6,42,7777]，不纳入 A4（多种子复核留待后续任务）。

确认后进入 F1。另记录基础设施事项：

- `unified_evaluator._collect_width_histogram/_pad_row` 存在 CPU/CUDA 设备混用 bug；
  原筛查与本次 F0 均以 `--no-widths` 运行故未触发，主指标不受影响；
  在 F2 训练开始前作为独立修复 commit 处理，保证正式 cohort 训练后可以
  直接产出完整诊断而不改动任何已冻结的评估口径。
- F1 所需协议冻结与 dry-resolve 已完成预检（六个 run 身份字段一致，
  manifest 前缀 367b13 实测吻合），确认后立即发射。
