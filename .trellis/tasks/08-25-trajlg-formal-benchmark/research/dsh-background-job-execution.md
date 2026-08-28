# DeepSeek Harness Background-Job Execution Policy

## Why this exists

本任务包含数小时训练，但执行 agent 不应为了等待训练持续 `job_output` / `sleep` 轮询。

DeepSeek Harness 当前 first-party job runtime 已支持：

```text
bash(run_in_background=true)
→ returns job id immediately
→ job finishes
→ tool-jobs sends completion notice to owner
→ if owner is idle, completionDelivery=wakeup opens a follow-up turn
```

因此本任务使用事件驱动 completion wakeup，而不是 polling。

官方 first-party 组件：

- `@deepseek-ai/dsh-tool-bash`：`run_in_background=true` 将长命令注册成 background job；
- `@deepseek-ai/dsh-jobs-local`：本地 job runtime；
- `@deepseek-ai/dsh-tool-jobs`：`job_output/job_list/job_kill` 与完成通知。

## Required behavior for this task

执行 agent：

1. 启动长训练时使用 DSH bash tool 的 `run_in_background=true`；
2. 保存 job id；
3. 只做一次启动健康检查；
4. 有独立工作时继续独立工作；
5. 没有独立工作时直接结束当前 turn；
6. 等 job completion 自动唤醒后再读取最终输出并进入下一 Trellis item；
7. 禁止 `while job running; sleep ...`；
8. 禁止高频 `job_output` / `job_list`；
9. `job_output(wait=true)` 只在当前步骤真正被该 job 阻塞且必须同步拿结果时使用。

## Recommended profile configuration

若当前 profile 已加载 first-party jobs，保持：

```yaml
- name: '@deepseek-ai/dsh-jobs-local'
- name: '@deepseek-ai/dsh-tool-jobs'
  config:
    completionDelivery: wakeup
    maxConsecutiveWakes: 8
```

`completionDelivery` 默认就是 `wakeup`；本任务建议把 `maxConsecutiveWakes` 从默认 3 提高到 8，原因是完整分支流程可能包含多个连续无人输入的训练 stage。不要设成无界。

bash background support：

```yaml
- name: '@deepseek-ai/dsh-tool-bash'
  config:
    enableRunInBackground: true
```

该字段默认也是 `true`。

如果当前 DSH 版本/profile 中没有 `run_in_background` 或 `job_output`，不要用 shell `nohup ... &` 假装等价后继续无人值守流程；先修复/升级 DSH composition，使 job runtime 可见。

## Important distinction: DSH job vs raw shell background

推荐：

```text
bash tool call with run_in_background=true
```

不推荐仅做：

```bash
nohup python train.py ... &
```

后者只是 OS background process；如果没有由 DSH job runtime 注册，进程完成本身不会形成 agent 的 completion wakeup。

## GPU4/5 pair as one DSH job

为了减少 wake 次数，一个 stage 中 GPU4/5 的成对训练由**一个** DSH background bash job 托管：

```bash
set -o pipefail
<GPU4 command> & p4=$!
<GPU5 command> & p5=$!
wait "$p4"; s4=$?
wait "$p5"; s5=$?
[ "$s4" -eq 0 ] && [ "$s5" -eq 0 ]
```

这样 DSH 只需在整个 pair 完成时唤醒一次 agent。

## Wake-budget discipline

`tool-jobs` 的 completion wake 是有界的。任何用户撰写的新消息都会重置预算；后台 job 自己的 completion notice 不会重置预算。

本任务建议 `maxConsecutiveWakes=8`，同时每个 pair 包成单 job，以避免默认 3 次 wake 在无人值守多阶段流程中提前耗尽。

如果 wake budget 用尽，后续完成通知可能只进入 inbox、等待下一条用户消息；这不是训练失败，不得因此重复启动同一个实验。
