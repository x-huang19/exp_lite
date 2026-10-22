# Design

基点/HEAD 58e8867，工作区初始干净，无相关差异。复用现有数据模块、模型包装、loss、unified evaluator及正式预算。v4 opt-in 隔离旧协议；逐线 metadata 仅进入 loss/evaluation，forward 不取真值。A2-S signed ±1,2,4,8、offset ±3，null 联合归一化，pre-Drift QKV，C=N/max(m,eps)，残差一次乘 m，hidden=28。分割弱正/off负/unknown忽略，实际发射频率真值，同场景背景不变。

边界：data 新协议生成/targets/batch；metrics 共用评价；blocks+wrapper+loss 可选替换；experiment/config/launcher 匹配预算。旧路径默认不变。GPU仅4/5，首seed42，然后共同6/7777；no-corr仅42一次。
