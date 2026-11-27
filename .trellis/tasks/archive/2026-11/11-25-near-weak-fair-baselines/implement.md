# 执行计划

## 先锁训练账

固定第七轮 A（末步 SHA-256 前缀 `9d49947a`），直接复用已归档输出。按实际传入下一阶段的权重追溯，每个被继承的阶段只计一次。三条方法的首段均从各自的随机初始化开始，使用 seed 42、有效 batch 8、同一主训练集的 2,400 次更新。FLDNet 和 MDL 已有自己的末步权重，三方实际主视图序列摘要均为 `d79463aa…bcac4`。[稠密骨干训练收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/single-band-dense-hann-20261122a/results/arms/dense+h/training.json) · [FLDNet 训练收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/weak-line-paper-baselines-20261121a/fldnet-training.json) · [MDL 训练核验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/weak-line-paper-mdl-full-20261121a/training-verification.json)

| A 实际继承的阶段 | 各基线要对齐的母场景及输入 | 成功更新 | 主视图曝光 | 附带关弱曝光 |
| --- | --- | ---: | ---: | ---: |
| 稠密 f＋H 骨干 `dc6884e4` | 原主集 9,600 母（7,200 合成、2,400 实录背景），两轮 | 2,400 | 19,200 | 0 |
| 第三轮 B，随机初始化的 32 槽读出 `99e42d21` | 原主集＋576 个扩充母，8 轮 | 10,176 | 81,408 | 0 |
| 第四轮 ranking → 第五轮 frame → 第六轮 exactly_one → 第七轮 A | 同一 10,176 母，每段重新走原 8 轮，逐次挂接原关弱视图 | 4 × 10,176 | 4 × 81,408 | 4 × 376 |
| **全程** | **同一批物理场景重复曝光** | **53,280** | **426,240** | **1,504** |

第六轮末步 `f5749cb4` 是 A 末段的直接初值。早期 9 槽、第二轮 32 槽对照、第七轮 B 及第八、九轮都不计入这条权重链。记录每段被训练／冻结的部分、初末权重 SHA、清单与实际输入序列摘要。等预算指训练数据曝光和优化步数，各方法的监督、可训练参数和单步成本照实登记。[第三轮入口](../../../../../scripts/direct_line_query_control.py) · [第四轮排程与数据清单](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-ranking-20261123a/validation/protocol.json) · [第五轮](../../../../../scripts/direct_line_query_context.py) · [第六轮](../../../../../scripts/direct_line_query_exactly_one.py) · [A 的末段收据](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/A/training.json)

## 执行顺序

1. **封存比较输入。** 核验原训练清单 `bd14bbf0…`、扩充清单 `ee573859…`、验证清单 `8a8d3aef…` 和三方初值。两条基线读同一原始混合谱，各自做一次原生预处理。共用原训练／验证的母键和录音划分，以及可定位和实录背景未知的标注约定。排程只用 A 的原数据，排除 64 个多线挑战母、独立开关补集及第九轮的 960 个替换母。先封存主表的母帧键和评价脚本。历史 2,400 步结果另列短预算表。
2. **只补缺少的训练。** 各基线从自己已核验的 2,400 步权重继续，依表各补 **50,880 步**，每段用原种子和相同顺序。依 `protocol.json` 的 `unique` 回读母键、视图名和文件摘要，按 `order` 取数。第一段续训只取主索引（原序列 `83b36b12…`），其后四段附上原配对索引（每段整数排程 `384d65e4…`）。每次更新用 8 个主母，附带视图与原母同批、按母归一，不另加一步。阶段间保留权重，并在 A 的阶段边界新建各自的原生优化器。段内中断则从已保存的更新号、优化器及随机状态恢复。记录实际消费的有序母键和视图摘要、步数、附带计数、单卡时长及显存。
3. **两条基线沿用各自的方法。** FLDNet 从 `f23ed64a…` 起，保留单通道背景均衡、有效格 BCE＋0.3 倍局部结构损失、AdamW `1e-4` 和原提峰插值。MDL 从 `9b098c76…` 起，保留既有 3d_query 单谱图适配、原生短段先验、预测框和框内梯度恢复、Adam `1e-5`、微批 2 和有效批 8。各基线从逐源标签生成自身像素／框监督，按原生接口处理空母、0–9 源和未知背景。推理只读混合谱，框和频率点均由模型生成。[FLDNet 入口](../../../../../scripts/single_band_fldnet_baseline.py) · [MDL 单谱图适配](../../../../../scripts/single_band_mdl_baseline.py) · [MDL 训练](../../../../../scripts/single_band_mdl_train.py)

   **MDL 先复用已完成的复现。** 100 步训练侧筛查曾失败。后续正式训练从随机初值完成了 2,400 步，并已验证和测试。旧测试 136 个可见弱帧仅 7 帧有门前候选、3 帧过门，采用旧的 540 条假轨迹预算。用既有 2,400 步验证缓存与同预算前缀的 FLDNet 重算本任务的**误报点**主指标。缓存缺失才用同一权重补导一次，核验验证母键、时频轴、30–285 Hz、预测框到逐帧频率／分数及空输出。接口与权重吻合即续训，低召回照常计分。无法复现预测输出时记录最先失配的环节，MDL 单列为已核实的短预算结果或缺项，继续完成 FLDNet 主对照。按旧单 A100 吞吐粗估，两条续训分别约 2.6 和 39 GPU 小时，另计导出与评价。[MDL 旧终态](../11-21-weak-line-paper-baselines/CURRENT_STATE.md#mdl-测试终态与三组对照) · [预测恢复核验](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/weak-line-paper-mdl-full-20261121a/evaluation-preflight.json) · [恢复与导出入口](../../../../../scripts/single_band_mdl_evaluate.py)

4. **锁末步，交一张主表。** 给预算对齐的末步模型做一次冻结验证。使用第七轮评分器快照，先从缓存复核 A 的主值及实际误报 27,801，再依 PRD 为各基线在完整标注组各定一次工作点。近邻、开关、拥挤、回升沿用该点。逐帧主表直接用模型频率及分数，接续只用于回升附表。合法空输出记零命中，缺失的产物标为缺项。交付训练账、各法实际误报、整组两项命中与配对区间、三项边界和母帧标识，结论注明来自冻结开发验证。旧测试仅用于说明历史复现。[主表规则](prd.md) · [冻结评分器](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-far960-20261125a/preparation/round7_single_band_frame_detection.py) · [A 输出摘要](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/direct-line-query-owner-20261124a/validation/A/readout.json) · [原边界数据](../../../11-23-direct-line-query/CURRENT_STATE.md)
