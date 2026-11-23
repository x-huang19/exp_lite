# Trellis 工作流

## Phase Index

计划 → 执行 → 交接。新任务只写影响下一步决定的目标、比较口径、执行顺序和停点。用户指定交给另一个模型时，停在 planning。当前任务读自己的 PRD、执行计划和运行检查点。

遵循[仓库指南](../AGENTS.md)。四份根目录课题文档由维护者在用户审阅并同意具体改动后更新。日常发现记在任务内。新课题日志一律使用上海启动日 `log/YY-MM-DD/<运行名>/`，续跑使用原日期。

[workflow-state:no_task]
先核对请求和所在分支。用户要求创建任务时直接建立；小改动可以直接处理。
[/workflow-state:no_task]

[workflow-state:planning]
写明分母、证据、执行顺序和停止条件。交接任务保持 planning。
[/workflow-state:planning]

[workflow-state:planning-inline]
确认 PRD 与执行计划可独立使用。按授权范围交接或执行。
[/workflow-state:planning-inline]

[workflow-state:in_progress]
读取任务检查点，核对产物后继续下一项。研究发现进入任务；四份根文档的改动先送用户审阅。
[/workflow-state:in_progress]

[workflow-state:in_progress-inline]
按同一任务、证据和用户授权执行，沿用原实验与原日志日期。
[/workflow-state:in_progress-inline]

[workflow-state:completed]
报告结论、依据、限制和终态。文档更新、提交与推送依仓库指南办理。
[/workflow-state:completed]

## Phase 1: Plan

#### 1.0 Create task

有创建请求时运行 `.trellis/scripts/task.py create`。交接用 `--no-start`。

#### 1.1 Requirement exploration

在 `prd.md` 定义问题、共享输入、指标、分母、验收与停止条件。需要多步实施时用 `implement.md` 说明执行次序。

#### 1.2 Research

优先引用已有的源码、任务和产物，补查影响决策的缺口。

#### 1.3 Configure context

上下文清单只引用本任务需要的规范和研究材料。

#### 1.4 Activate task

执行者接到实施要求后用 `task.py start <任务目录>` 激活。

#### 1.5 Completion criteria

接手者应能独立找到输入、复算基准、按停点报告。

## Phase 2: Execute

#### 2.1 Implement

按 PRD 顺序执行。变更留在本任务范围，运行记录使用一个检查点。新实验读[运行约束](spec/engineering/experiment-runtime.md)。

#### 2.2 Quality check

按变更验证。实验核对清单、单位、分母、假线、运行终态；文档检查引用与事实。到达停点就记录结果。

#### 2.3 Rollback

定位失效阶段，保留失败记录与已验证输入，从必要边界恢复。

## Phase 3: Finish

#### 3.2 Debug retrospective

只记录影响复现或下一步的失败原因与修正。

#### 3.3 Spec update

在任务里列拟议修改及依据。四份根目录课题文档须经用户审阅同意具体修改后，由维护者更新。

#### 3.4 Commit changes

检查差异、相关产物和工作树状态。仅在用户明确要求时提交或推送。

#### 3.5 Wrap-up reminder

写清楚做了什么、有效分母、结论边界及后续动作。按实际完成状态交接或归档。
