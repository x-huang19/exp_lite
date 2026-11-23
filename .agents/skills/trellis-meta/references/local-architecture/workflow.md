# 本地工作流结构

[项目工作流](../../../../../.trellis/workflow.md)定义 Plan、Execute、Finish；[仓库指南](../../../../../AGENTS.md)定义课题文档与日志约定。修改阶段行为时核对这两个入口。

`get_context.py --mode phase` 读取 Phase Index，`--step 2.1` 等参数按编号提取步骤。保留阶段标题、步骤编号，以及供 hook 读取的成对 `workflow-state` 标记。任务 status 和执行者的交接记录共同指明下一步。

四份根目录课题文档由维护者在用户审阅同意具体变更后更新。新增研究结果先留在任务内。根目录下的新课题日志统一放在 `log/YY-MM-DD/<运行名>/`，取上海启动日。
