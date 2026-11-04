# 执行检查点

独立工作树从 3b44d40 出发，原工作区保留。阶段记录、路径及旧产物身份见 REPORT.md。

原360对已完成生成和严格源几何审核：66对具备合法可分的非弱源，其中只有8对有至少1 Hz可用位移。按用户要求先补数据覆盖，不能据此扩训。

下一步先使用同一生成分布，从1440个事先固定的场景种子中按几何元数据分层选至多360对；不读取模型输出，不调整漂移参数。新增1080个C场景CPU重建；原360对逐线结果复用。命令 `scripts/motion_evidence_pool.py runs/motion_correspondence_20261104`，podID4，两个CPU worker，不占GPU；先写 plan.json，结果写 diagnostic_pool_v1，禁止覆盖。DO_NOT_RELAUNCH: YES。终态 complete.json；若失败保留现场定位，不盲目重启。

已启动 pod `huangxian-4-5877c47f64-gttbr`，父 PID/PGID 181878，worker PID 181956、181959，终端会话 66920。

候选池完成，84.8秒；1440对中严格来源可分的较大／小／静态位移组分别32／83／153对，按预登记取30／70／70并补足360对。选择完全基于真值几何，样本并非自然分布。开始 `scripts/motion_evidence_selected.py runs/motion_correspondence_20261104`，复用原有已审核对，仅重建新入选对的五变体；2 CPU worker，计划写 `variant_audit_plan.json`，终态 `variant_audit_complete.json`，DO_NOT_RELAUNCH: YES。

五变体审核完成：原256对复用、新104对重建，33秒。发现卷积标称采样锚点 (4t,2f) 不同于原诊断块中心 (4t+2,2f+1)，监督已改按锚点构造；冻结的事件清单不改变。需用相同已保存逐线轨迹重核锚点，然后 `scripts/motion_evidence_anchor_masks.py runs/motion_correspondence_20261104` 仅重建360个 C 输入以核验实际 valid mask；2 CPU worker，不做模型前向，计划/终态 `anchor_masks_plan.json` / `anchor_masks_complete.json`，DO_NOT_RELAUNCH: YES。若无该核验，135对及24对 >=1Hz 只是几何上界。

A100 最近检查四张均有其他任务，无训练启动。完成数据合同、监督集成和性能验证后再核验资源；若依然占用，不迁移到其他GPU启动长作业。

锚点 valid mask 审核完成：135对有严格可分非弱源，24对至少一次位移≥1 Hz，1020查询－lag；完整结果在 `runs/motion_correspondence_20261104/diagnostic_pool_v1/anchor_masks_complete.json`。目前 18 项 CPU 测试通过，开启辅助损失在小模型上有 Q/K 和共享尺度梯度，关闭时预测逐位一致。四 C 样本目标生成约2.8秒，下一项是按相同真实样本验证 CPU 加速，不改变目标语义，然后待 A100 空闲完成全步测速与训练配置；尚未启动正式训练。
