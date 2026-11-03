# 已完成训练的标量与配置

每组目录中的 `scalars.csv` 从原 TensorBoard 事件文件提取全部数值标量，列为
`step,wall_time,tag,value`；按原事件顺序保留，不采样、不平滑、不去重。
`wall_time` 是事件原始 Unix 时间。每组356,260行标量、72个tag，step范围
0–36449；末条标量step与末轮checkpoint的global_step 36450相差一个编号，
导出没有调整step。逐tag行数、来源路径和SHA256见 `manifest.json`。

`config_final.yaml` 是各次训练实际写出的最终配置，与同一run的
`config_at_fit.yaml`逐字节一致；配置包含当时容器中的绝对路径。
原始事件文件、checkpoint、预测缓存及正式评估结果仍保留在对应run目录。
