# claude_code_update.md

# 基于局部—全局关系与轨迹对齐的线谱检测网络升级方案

## 0. 任务定位

### 0.1 当前代码基线

```text
repository: x-huang19/exp_lite
branch: exp
reviewed commit: 671438811c998db0f1ca228408197849928a1731
current model: BiEGPGLGNetLite
```

当前网络主链路：

```text
PhysicsInputAdapter
→ NarrowbandRidgeEncoder
→ deepest ShortLongTemporalMixer
→ EvidenceBoundedResidual
→ PlainUNetDecoder
→ Segmentation Head
```

当前输入与特征尺度：

```text
Input: [B, 1, 256, 256]

raw_plus_equalized:
[B, 2, 256, 256]

L1:
[B, 32, 256, 256]

L2:
[B, 64, 128, 256]

L3:
[B, 128, 64, 128]

L4:
[B, 256, 32, 64]

L5:
[B, 512, 16, 32]
```

### 0.2 当前训练和代码暴露出的关键瓶颈

1. 当前全局时间建模只作用于`L5=[B,512,16,32]`。
2. 输入频率分辨率约为1 Hz/bin，而L5约为8 Hz/cell。
3. 仿真中的非恒频轨迹长期变化只有2–5 Hz，因此在L5中只对应约0.25–0.625个频率单元。
4. 当前`TemporalConvSSMBlock`把特征重排为`[B×F,C,T]`，每个频率位置独立处理，无法显式建立跨频率漂移关系。
5. 6–48帧中断在L5时间轴上压缩为约0.375–3个单元，短中断可能被直接抹平。
6. Global correction只在最深层注入一次，后续高分辨率Decoder没有再次执行Global-to-Local校准。
7. `gamma`从0开始，Local evidence被detach，Local BCE又可能偏保守，全局分支存在训练初期被抑制的风险。
8. 普通双线性上采样可能导致一像素宽线谱变宽，Exact F1低于容差指标。
9. TensorBoard显示损失下降与固定0.5阈值下的F1不完全同步，说明概率标定、Local辅助监督和结构能力存在混杂。
10. online动态生成最终优于早期固定样本，但固定SNR阶段通常较早达到峰值，Mixed阶段更稳定。

### 0.3 本轮目标

本轮从网络结构上升级，但不采用无约束堆模块的方式。

核心目标：

```text
局部：
保持窄带纹理、瞬时能量证据、短时连续性和精确频率位置。

全局：
建立跨时间、跨相邻频率的轨迹一致性，建模持续、漂移、中断和重现。

关系：
显式判断局部证据和全局轨迹之间的支持、冲突和不确定性，
而不是简单concat或单次残差相加。
```

最终建模原则：

\[
\boxed{
\text{Local Ridge Evidence}
\rightarrow
\text{Trajectory-aligned Global Memory}
\rightarrow
\text{Relation-gated Local Restoration}
}
\]

---

# 1. 文献调研后的结构启示

## 1.1 CVPR 2026：Global-Local Decoupling

`Efficiency Follows Global-Local Decoupling`提出：

- 局部分支负责保持细粒度表示；
- 紧凑全局分支负责聚合上下文；
- 通过学习门控让全局信息调制局部特征；
- 不把局部和全局目标完全缠绕在同一高成本模块中。

迁移结论：

```text
不要把全局模块直接替代局部Encoder。
应保留NRE作为局部主干，
将全局推理放在独立的紧凑轨迹分支中，
再通过有界关系门控恢复到局部网格。
```

## 1.2 CVPR 2026：Global Query + Frame-level Query

`Fast Spatial Tracking with Visual Geometry Transformer`采用：

- 全局嵌入分支；
- 帧级细粒度分支；
- 单向或双向交互模块；
- 全局分支优化整段轨迹；
- 帧级分支优化精确位置。

迁移结论：

```text
线谱检测不应只用一个粗粒度Global Feature。
应同时保留：
1. 整段轨迹级表示；
2. 每个时间—频率位置的局部表示；
3. 两者之间的双向交互。
```

## 1.3 CVPR 2026：Temporal Aggregate-and-Restore

`Beyond Static Frames: Temporal Aggregate-and-Restore Vision Transformer`采用：

- 面向具体目标的时间聚合；
- 将聚合后的全局时间信息恢复回当前高分辨率Token；
- 在保持全局上下文的同时提高精确定位。

迁移结论：

```text
全局信息不能只停留在bottleneck。
应从中分辨率局部特征聚合轨迹记忆，
再恢复到L3/L2高分辨率局部网格。
```

## 1.4 CVPR 2026 Findings：Motion-aware Dynamic Scan

`MVSSM: Motion-aware Visual State Space Model`不再沿固定方向扫描，而是沿运动轨迹动态扫描。

迁移结论：

```text
当前按固定频率位置做时间扫描不适合2–5 Hz漂移。
需要预测或估计频率位移，
先将跨帧特征沿候选轨迹对齐，
再执行长时间建模。
```

## 1.5 CVPR 2025：Deformable Visual State Space

`DefMamba`指出固定扫描顺序不能充分使用二维结构，引入动态可变形扫描路径。

迁移结论：

```text
线谱全局模块应该具备可变频率路径，
不能只处理垂直时间线。
```

## 1.6 CVPR 2024：Correlation Structure Modeling

`Learning Correlation Structures for Vision Transformers`通过卷积识别Query-Key相关图中的时空结构。

迁移结论：

```text
线谱轨迹可以通过局部相关体显式表示：
不同时间间隔、不同频率偏移下的相关响应，
能够直接描述恒频、缓慢漂移、断续重现和结构化干扰。
```

## 1.7 CVPR 2024：TransNeXt

`TransNeXt`采用：

- 聚合注意力获得全局感受；
- 卷积GLU增强局部建模；
- 不依赖不断堆叠才能交换信息。

迁移结论：

```text
局部卷积和全局交互可以在同一Stage内并行，
但必须保持职责清楚，不应让Global分支替代Local Ridge表示。
```

## 1.8 CVPR 2025：MambaVision与MambaOut

`MambaVision`表明Mamba和Attention混合比单一模块更适合视觉长程建模。

`MambaOut`提醒：

- Mamba并不是对所有视觉任务自动有效；
- 在长序列Dense Prediction中更有探索价值；
- 是否有效取决于序列结构是否和任务匹配。

迁移结论：

```text
本项目不直接引入纯Mamba Backbone。
第一版使用轨迹对齐 + 轻量全局Memory。
SSM只作为可选的长时间Mixer，
不把Mamba作为论文创新点本身。
```

---

# 2. 推荐最终框架：BiEGTrajLGNet

新模型命名建议：

```text
BiEGTrajLGNet
```

含义：

```text
Bi-directional Evidence-Guided
Trajectory-aware Local-Global Network
```

不要直接覆盖：

```text
BiEGPGLGNetLite
```

必须保留旧模型作为严格Baseline。

新增主链路：

```text
Input Adapter
  ↓
Local Narrowband Ridge Encoder
  ├─ L1 / Local Evidence Head
  ├─ L2 / Fine Local Grid
  ├─ L3 / Trajectory Analysis Grid
  ├─ L4 / Coarse Semantic Context
  └─ L5 / Optional Deep Context

L3 + Local Evidence
  ↓
Local Correlation Volume
  ↓
Trajectory-Aligned Temporal Aggregation
  ↓
Compact Trajectory Memory
  ↓
Relation-Gated Aggregate-and-Restore
  ├─ restore to L3
  └─ restore to L2

Restored Multi-scale Decoder
  ↓
Thin-Line Refinement Head
  ↓
Segmentation Logits
```

---

# 3. 为什么全局主分支必须从L5移动到L3

## 3.1 L3分辨率

```text
L3 = [B,128,64,128]
```

对应：

```text
时间：
输入4帧约对应L3的1个时间单元。

频率：
输入2 Hz约对应L3的1个频率单元。
```

因此2–5 Hz漂移在L3上约为：

```text
1–2.5个频率单元
```

可以被局部相关和动态采样模块感知。

6–48帧中断在L3上约为：

```text
1.5–12个时间单元
```

也比L5更适合建模。

## 3.2 L5保留作用

L5不删除，但不再作为唯一Global Reasoner输入。

L5可用于：

- 提供场景级上下文；
- 估计全局背景状态；
- 给Trajectory Memory提供粗语义先验；
- Decoder最深层输入。

---

# 4. 模块一：Trajectory Correlation Volume

新增文件：

```text
src/module/blocks/trajectory_correlation.py
```

## 4.1 目标

在L3上显式计算：

```text
当前位置(t,f)
与
邻近时间(t+τ)、邻近频率(f+δ)
之间的相关性。
```

## 4.2 推荐配置

```yaml
trajectory_correlation:
  enable: true
  stage: 2
  embed_dim: 32

  temporal_lags: [1, 2, 4, 8]
  frequency_offsets: [-3, -2, -1, 0, 1, 2, 3]

  normalize_qk: true
  temperature: 0.2
  correlation_conv_kernel: [3, 3]
```

这里`stage: 2`对应Python的`features[2]`，即L3。

L3频率每个cell约2 Hz，`±3`覆盖约`±6 Hz`，能够覆盖当前2–5 Hz漂移。

## 4.3 计算方式

设：

\[
Q = \phi_q(L_3),
\qquad
K = \phi_k(L_3).
\]

对于每个时间lag和频率offset：

\[
C_{\tau,\delta}(t,f)
=
\frac{
Q(t,f)^\top
K(t+\tau,f+\delta)
}{
\sqrt d
}.
\]

输出：

```text
correlation:
[B, N_lag, N_offset, T3, F3]
```

为了控制显存，不要一次展开成超大im2col。

推荐实现：

```python
for lag in temporal_lags:
    shifted_time = shift_with_mask(k, lag, dim=-2)

    for offset in frequency_offsets:
        shifted = shift_with_mask(
            shifted_time,
            offset,
            dim=-1,
        )

        corr = (
            q * shifted
        ).sum(dim=1, keepdim=True)
```

需要同时生成：

```text
valid_correlation_mask
```

边界位置不能用零填充后的假相关参与softmax。

## 4.4 相关结构编码

相关体不是直接取最大值。

先经过轻量结构编码：

```text
Correlation Volume
→ reshape [B, N_lag*N_offset, T3, F3]
→ depthwise 3×3
→ pointwise 1×1
→ GELU
→ offset logits + confidence
```

输出：

```text
offset_logits:
[B, N_lag, N_offset, T3, F3]

trajectory_confidence:
[B, 1, T3, F3]
```

## 4.5 必须记录

```text
traj/correlation_max_mean
traj/correlation_entropy
traj/confidence_mean
traj/confidence_on_positive
traj/confidence_on_negative
```

---

# 5. 模块二：Trajectory-Aligned Temporal Aggregation

新增文件：

```text
src/module/blocks/trajectory_aligned_mixer.py
```

## 5.1 核心思想

当前模块：

```text
固定频率f
沿时间轴扫描。
```

新模块：

```text
先根据相关体估计跨时间频率偏移，
沿候选轨迹采样，
再执行时间聚合。
```

## 5.2 第一版不要预测任意二维offset

时间位置由预设lag确定，只预测频率偏移。

这样：

- 物理含义清楚；
- 参数少；
- 容易审计；
- 避免动态二维Deformable Attention失控。

## 5.3 软对齐

对于每个lag：

\[
w_{\tau,\delta}(t,f)
=
\operatorname{softmax}_{\delta}
C_{\tau,\delta}(t,f).
\]

对齐特征：

\[
A_{\tau}(t,f)
=
\sum_{\delta}
w_{\tau,\delta}(t,f)
L_3(t+\tau,f+\delta).
\]

聚合：

\[
A(t,f)
=
\sum_{\tau}
\alpha_{\tau}(t,f)
A_{\tau}(t,f).
\]

其中：

```text
alpha_tau
```

由小型Conv预测并在lag维softmax。

## 5.4 结构

```text
L3
→ trajectory aligned neighbors
→ concatenate [current, aligned contexts]
→ 1×1 projection
→ short temporal depthwise conv
→ long temporal mixer
→ residual output
```

推荐：

```yaml
trajectory_mixer:
  short_kernel: 5
  long_kernel: 9
  temporal_groups: 4
  use_bidirectional: true
  residual_scale_init: 0.05
  residual_scale_max: 0.30
```

## 5.5 长时间Mixer选择

默认：

```text
Grouped Temporal ConvSSM
```

不要强依赖`mamba_ssm`。

可选：

```yaml
long_mixer_type:
  conv_ssm
  transformer
  mamba
```

默认：

```yaml
long_mixer_type: conv_ssm
```

Mamba仅作为后续可选消融。

## 5.6 关键诊断

```text
traj/offset_abs_mean
traj/offset_abs_p95
traj/offset_boundary_ratio
traj/lag_weight_1
traj/lag_weight_2
traj/lag_weight_4
traj/lag_weight_8
traj/aligned_residual_ratio
```

若`offset_boundary_ratio`长期较高，说明offset范围过小或模型在利用边界伪特征。

---

# 6. 模块三：Compact Trajectory Memory

新增文件：

```text
src/module/blocks/trajectory_memory.py
```

## 6.1 目标

不在全部`T×F`位置上执行全局Self-Attention。

把整段线谱场景压缩成少量轨迹记忆：

```text
K = 12或16个Trajectory Memory Tokens
```

每个Token对应：

- 一条潜在线谱；
- 一个成簇轨迹；
- 一种稳定背景结构；
- 或一个尚不确定的全局轨迹假设。

## 6.2 Evidence-guided动态Token化

不要只使用固定learnable query直接池化L5。

使用L3和Local evidence：

\[
P_{\mathrm{local}}
=
\sigma(Z_{\mathrm{local}}).
\]

将Local evidence降采样到L3：

```text
[B,1,64,128]
```

Token assignment：

```python
assignment_logits = token_assigner(
    torch.cat(
        [
            l3,
            local_evidence_l3,
            local_uncertainty_l3,
        ],
        dim=1,
    )
)
```

输出：

```text
[B,K,T3,F3]
```

空间softmax后加权池化：

```text
memory:
[B,K,Cm]
```

## 6.3 加入坐标矩

每个Memory Token同时池化：

```text
mean_time
mean_frequency
time_variance
frequency_variance
local_evidence_mean
```

通过MLP投影后加入Token。

这样Memory具有明确轨迹位置和跨度信息。

## 6.4 Memory更新

推荐：

```text
2层PreNorm Transformer Encoder
K=16
dim=192
heads=4
MLP ratio=2
dropout=0
```

因为K很小，全局Self-Attention计算量很低。

可选混合：

```text
第1层：Temporal/SSM-style token mixer
第2层：Self-Attention
```

但第一版不必引入额外Mamba依赖。

## 6.5 避免Token塌缩

只增加诊断，第一版不增加复杂Token匹配损失。

记录：

```text
memory/assignment_entropy
memory/token_cosine_mean
memory/token_usage_min
memory/token_usage_max
memory/effective_token_count
```

若Token明显塌缩，再考虑很小的Token diversity regularization。

---

# 7. 模块四：Relation-Gated Aggregate-and-Restore

新增文件：

```text
src/module/blocks/relation_gated_restore.py
```

## 7.1 不是普通Cross-Attention

恢复模块必须显式建模局部与全局的关系。

对每个局部位置计算：

```text
local evidence
local uncertainty
local-global agreement
global memory confidence
neighborhood support
```

## 7.2 Local uncertainty

\[
U_{\mathrm{local}}
=
4p(1-p).
\]

性质：

```text
p≈0或1：
不确定性低。

p≈0.5：
不确定性高。
```

这允许Global在局部弱、但并非明确背景的位置发挥作用。

## 7.3 Global-to-Local恢复

局部特征作为Query，Memory Token作为Key/Value：

\[
G_i
=
\operatorname{CrossAttn}
(L_i,M,M).
\]

局部—全局一致度：

\[
A_i
=
\cos(
W_lL_i,
W_gG_i
).
\]

关系门控：

\[
R_i
=
\sigma
\left[
g(
p_i,
U_i,
A_i,
N_i,
\|G_i\|
)
\right].
\]

有界恢复：

\[
L_i'
=
L_i
+
\alpha
R_i
W_oG_i.
\]

其中：

```text
alpha_init = 0.05
alpha_max = 0.30
```

不要从0初始化，避免Global分支早期无梯度。

## 7.4 四种关系状态

门控应该能够学习：

### Local强，Global强

```text
支持：
保持或轻度增强。
```

### Local弱，Global强，Local不确定

```text
弱线或中断：
允许Global恢复。
```

### Local强，Global弱或冲突

```text
瞬态干扰：
抑制Global支持，不盲目延长。
```

### Local弱，Global弱

```text
背景：
不产生正向修正。
```

## 7.5 恢复层级

至少恢复到：

```text
L3
L2
```

推荐：

```yaml
restore_stages: [2, 1]
```

不建议第一版恢复到L1，因为：

- L1尺寸太大；
- 容易增加H0细碎虚警；
- 计算开销显著。

## 7.6 必须记录分状态Gate

根据Local probability和Global confidence做日志分桶：

```text
restore/gate_local_high_global_high
restore/gate_local_low_global_high
restore/gate_local_high_global_low
restore/gate_local_low_global_low
restore/correction_to_local_ratio_l3
restore/correction_to_local_ratio_l2
restore/alpha_l3
restore/alpha_l2
```

---

# 8. 模块五：Thin-Line Preserving Decoder

新增文件：

```text
src/module/blocks/thin_line_decoder.py
```

## 8.1 当前问题

普通双线性上采样可能造成：

- 线谱概率在频率方向扩散；
- Exact Precision下降；
- ±1 bin指标远高于Exact指标。

## 8.2 第一版结构

每一级：

```text
bilinear upsample
→ concat restored skip
→ 3×3 local refinement
→ frequency sharpening residual
```

频率锐化：

```python
freq_refine = depthwise_conv(
    x,
    kernel_size=(1, 3),
)

time_refine = depthwise_conv(
    x,
    kernel_size=(3, 1),
)

x = x + proj(
    torch.cat(
        [freq_refine, time_refine],
        dim=1,
    )
)
```

Final Head：

```text
3×3 refine
→ 1×3 frequency refine
→ 1×1 segmentation logits
```

## 8.3 不使用

第一版不要使用：

- 大核反卷积；
- CARAFE；
- PixelShuffle；
- 多个边缘头；
- Distance Transform Head。

先确认简单的方向性Refine是否改善Exact F1。

---

# 9. 新模型完整Forward

新增：

```text
src/model/BiEGTrajLGNet.py
```

伪代码：

```python
class BiEGTrajLGNet(nn.Module):
    def forward(self, x):
        output_size = x.shape[-2:]

        x_in = self.input_adapter(x)

        local_features, local_logits = self.nre(
            x_in
        )

        l1, l2, l3, l4, l5 = local_features

        corr = self.trajectory_correlation(
            l3
        )

        l3_aligned, traj_logs = (
            self.trajectory_mixer(
                l3,
                corr,
            )
        )

        memory, memory_logs = (
            self.trajectory_memory(
                l3_aligned,
                local_logits,
                coarse_context=l4,
            )
        )

        l3_restored, restore3_logs = (
            self.restore_l3(
                l3,
                memory,
                local_logits,
            )
        )

        l2_restored, restore2_logs = (
            self.restore_l2(
                l2,
                memory,
                local_logits,
            )
        )

        # Deep context仍然保留，
        # 但不承担唯一Global Reasoner职责。
        deep = self.deep_context(
            l5
        )

        decoder_feature = self.decoder(
            deep,
            [
                l4,
                l3_restored,
                l2_restored,
                l1,
            ],
        )

        final_logits = self.seg_head(
            decoder_feature
        )

        final_logits = align_to_input(
            final_logits,
            output_size,
        )

        return {
            "seg": final_logits,
            "local": local_logits,

            "trajectory_correlation": corr,
            "trajectory_memory": memory,

            **traj_logs,
            **memory_logs,
            **restore3_logs,
            **restore2_logs,
        }
```

---

# 10. 配置文件

新增：

```text
config/model/bi_eg_traj_lg.yaml
```

建议配置：

```yaml
_target_: src.model.BiEGTrajLGNet.BiEGTrajLGNetConfig

in_channels: 1
num_classes: 1
input_size: [256, 256]

return_dict: true
is_random_length_train: false
frame_num_max: 256
freq_num: 256

input:
  enable_ota_preprocess: true
  input_mode: raw_plus_equalized
  equalized_detach: true

local_encoder:
  channels: [32, 64, 128, 256, 512]
  depths: [1, 1, 2, 2, 2]
  downsample_strides:
    - [1, 1]
    - [2, 1]
    - [2, 2]
    - [2, 2]
    - [2, 2]

  kernel_frequency: 3
  kernel_temporal: 5
  dilations: [1, 2, 3]

  use_local_contrast_gate: true
  ridge_head: true

  norm: group
  activation: gelu

trajectory_correlation:
  enable: true
  stage: 2
  embed_dim: 32

  temporal_lags: [1, 2, 4, 8]
  frequency_offsets:
    [-3, -2, -1, 0, 1, 2, 3]

  normalize_qk: true
  temperature: 0.2

trajectory_mixer:
  channels: 128

  short_kernel: 5
  long_kernel: 9
  groups: 4

  use_bidirectional: true
  long_mixer_type: conv_ssm

  residual_scale_init: 0.05
  residual_scale_max: 0.30

trajectory_memory:
  num_tokens: 16
  input_channels: 128
  memory_dim: 192

  depth: 2
  heads: 4
  mlp_ratio: 2.0

  use_local_evidence: true
  use_local_uncertainty: true
  use_coordinate_moments: true

relation_restore:
  stages: [2, 1]

  memory_dim: 192
  heads: 4

  alpha_init: 0.05
  alpha_max: 0.30

  use_local_evidence: true
  use_local_uncertainty: true
  use_agreement: true
  use_neighborhood_support: true

decoder:
  channels: [512, 256, 128, 64, 32]

  use_restored_l3: true
  use_restored_l2: true
  use_frequency_refine: true
  use_temporal_refine: true

  norm: group
  activation: gelu

loss:
  seg:
    type: asymmetric_focal
    weight: 1.0

    gamma_pos: 0.0
    gamma_neg: 4.0
    clip: 0.05

  local:
    type: bce
    weight: 0.05

  offset_smooth:
    enable: false
    weight: 0.01

diagnostics:
  log_gradients: true
  gradient_log_interval: 50

  log_offset_statistics: true
  log_memory_statistics: true
  log_relation_gate_states: true
```

---

# 11. 损失设计

## 11.1 第一版只保留两项损失

\[
\mathcal L
=
\mathcal L_{\mathrm{seg}}
+
0.05
\mathcal L_{\mathrm{local}}.
\]

不要同时增加：

- Token matching loss；
- Track identity loss；
- Dice；
- Centerline；
- Distance；
- 多个结构正则。

目标是先证明结构带来收益。

## 11.2 可选offset平滑

只有当offset出现明显抖动时再启用：

\[
\mathcal L_{\mathrm{offset}}
=
\left|
\Delta_t \hat{\delta}
\right|.
\]

必须只在：

```text
trajectory_confidence较高
```

的位置计算，避免背景offset被强制平滑。

默认关闭。

---

# 12. 训练策略

## 12.1 不再先跑60轮

第一轮结构验证：

```text
每个模型5个epoch
固定-20 dB或统一Mixed小数据
相同初始化seed
相同验证集
```

比较：

```text
Baseline Lite
TrajLG without Memory
TrajLG Full
```

## 12.2 正式课程

建议：

```text
阶段1：
-20 dB，3 epoch。

阶段2：
随机[-22,-18] dB，3 epoch。

阶段3：
随机[-24,-18] dB，3 epoch。

阶段4：
随机[-26,-18] dB，3 epoch。

阶段5：
随机[-28,-18] dB，3 epoch。

Mixed：
10–15 epoch。
```

不要每个固定SNR停留10轮。

## 12.3 三种数据策略

结构验证至少覆盖：

```text
offline_preaugmented
fixed_scene_online_render
dynamic_online
```

优先顺序：

1. fixed-scene-online-render：便于隔离结构收益；
2. dynamic-online：验证动态场景下泛化；
3. offline：检查固定样本过拟合与概率标定。

---

# 13. 必须执行的结构消融

## A0：当前Baseline

```text
BiEGPGLGNetLite
```

## A1：L3 Temporal Only

```text
L3
→ DriftAwareFrequencyMixing
→ TemporalConvSSM
```

无Correlation、无Memory。

回答：

```text
仅提高Global分辨率是否有效。
```

## A2：Trajectory Alignment

```text
A1
+
Correlation Volume
+
Soft Trajectory Alignment
```

回答：

```text
跨频率漂移对齐是否有效。
```

## A3：Compact Memory

```text
A2
+
Trajectory Memory
```

但暂不恢复到L2。

回答：

```text
轨迹级全局记忆是否有效。
```

## A4：Aggregate-and-Restore

```text
A3
+
Restore L3
+
Restore L2
```

回答：

```text
Global-to-Local恢复是否改善弱线和中断。
```

## A5：Thin-Line Decoder

```text
A4
+
Directional Frequency Refine
```

回答：

```text
Exact定位问题是否来自Decoder展宽。
```

---

# 14. 无训练推理消融

对同一个Checkpoint支持：

```yaml
inference_ablation:
  disable_trajectory_alignment: false
  disable_memory: false
  disable_restore_l3: false
  disable_restore_l2: false
  disable_frequency_refine: false
```

必须能够测试：

```text
Full

No Alignment

No Memory

No Restore

Local-only Decoder
```

不能每次都重新训练才能判断模块贡献。

---

# 15. 指标与TensorBoard

## 15.1 检测指标

必须统一为全验证集Micro统计：

```text
Exact Precision
Exact Recall
Exact F1

±1 bin Precision
±1 bin Recall
±1 bin F1

±2 bin Precision
±2 bin Recall
±2 bin F1

LLA
```

## 15.2 线宽

```text
predicted_line_width_mean
predicted_line_width_p95
```

## 15.3 H0

新增：

```text
H0 Pixel FAR

H0 Sample FAR:
一张图存在至少一个有效虚警连通域。

H0 Connected Components Mean

H0 Max Component Length

H0 Max Probability
```

## 15.4 Local—Global关系

```text
local_f1
final_f1
final_minus_local_f1

trajectory_confidence
trajectory_offset
memory_token_usage
restore_gate
restore_correction_ratio
```

## 15.5 梯度

```text
grad/local_encoder_l1
grad/local_encoder_l3
grad/trajectory_correlation
grad/trajectory_mixer
grad/trajectory_memory
grad/restore_l3
grad/restore_l2
grad/decoder
grad/seg_head
```

---

# 16. 代码修改清单

## 新增

```text
src/model/BiEGTrajLGNet.py

src/module/blocks/trajectory_correlation.py
src/module/blocks/trajectory_aligned_mixer.py
src/module/blocks/trajectory_memory.py
src/module/blocks/relation_gated_restore.py
src/module/blocks/thin_line_decoder.py

config/model/bi_eg_traj_lg.yaml
config/train_bi_eg_traj_lg.yaml

scripts/audit_bi_eg_traj_lg.py
scripts/profile_bi_eg_traj_lg.py
scripts/evaluate_bi_eg_traj_lg_ablations.py

tests/test_trajectory_correlation.py
tests/test_trajectory_alignment.py
tests/test_trajectory_memory.py
tests/test_relation_gated_restore.py
tests/test_thin_line_decoder.py
tests/test_bi_eg_traj_lg_forward.py
tests/test_bi_eg_traj_lg_gradients.py
tests/test_bi_eg_traj_lg_ablation_switches.py
tests/test_bi_eg_traj_lg_h0.py
```

## 修改

```text
src/build.py
src/task/LineSpecDetec.py
src/metrics/freq_line_diagnostics.py
```

## 复用

```text
src/module/PGLGNet.py
src/module/blocks/ridge_encoder.py
src/module/blocks/line_reasoner.py
src/loss/bi_eg_pglg_loss.py
```

---

# 17. 可以复用的已有代码

## 17.1 DriftAwareFrequencyMixing

已有：

```text
src/module/blocks/line_reasoner.py
```

中的：

```text
DriftAwareFrequencyMixing
```

可以作为A1的频率局部混合基线。

但它不能替代Trajectory Alignment，因为它仍是固定卷积邻域。

## 17.2 TemporalConvSSMBlock

可以继续作为长时间Mixer，但应作用于：

```text
已完成轨迹对齐的L3特征
```

而不是未经对齐的L5固定频率特征。

## 17.3 LineTokenPooler

当前已有简单Token Pooler。

不建议直接原样复用，因为：

- 只使用固定Learnable Queries；
- 从flatten feature直接池化；
- 没有Local evidence、坐标矩和不确定性。

可以保留其MultiheadAttention实现方式，但重写Token assignment。

---

# 18. 实现顺序

## Commit 1

```text
feat(traj-lg): add l3 global branch baseline
```

完成：

- L3 DriftAwareFrequencyMixing；
- L3 TemporalConvSSM；
- 不改Decoder。

## Commit 2

```text
feat(traj-lg): add local correlation trajectory alignment
```

完成：

- correlation volume；
- soft frequency alignment；
- offset diagnostics。

## Commit 3

```text
feat(traj-lg): add compact trajectory memory
```

完成：

- evidence-guided assignment；
- coordinate moments；
- memory transformer；
- token diagnostics。

## Commit 4

```text
feat(traj-lg): add relation-gated aggregate and restore
```

完成：

- restore L3；
- restore L2；
- relation-state diagnostics。

## Commit 5

```text
feat(traj-lg): add thin-line preserving decoder
```

完成：

- direction-aware refinement；
- line-width metrics。

## Commit 6

```text
feat(traj-lg): add inference ablation switches
```

## Commit 7

```text
test(traj-lg): add semantic, shape and gradient tests
```

## Commit 8

```text
feat(traj-lg): add training and evaluation configs
```

---

# 19. 单元测试要求

## 19.1 Shape

```python
x = torch.randn(
    2,
    1,
    256,
    256,
)

outputs = model(x)

assert outputs["seg"].shape == (
    2,
    1,
    256,
    256,
)

assert outputs["local"].shape == (
    2,
    1,
    256,
    256,
)

assert outputs[
    "trajectory_memory"
].shape[:2] == (
    2,
    16,
)
```

## 19.2 恒频轨迹

人工构造：

```text
一条固定频率水平线。
```

期望：

```text
offset接近0。
trajectory confidence高于背景。
```

## 19.3 斜线轨迹

人工构造：

```text
频率在整段内漂移4 Hz。
```

L3约漂移2个频率单元。

期望：

```text
预测offset方向正确。
Alignment后相关强度提高。
```

## 19.4 中断轨迹

人工构造：

```text
线谱中断16帧后重新出现。
```

期望：

```text
Memory仍保持相关Token。
Restore对中断邻域产生非零修正。
背景远离轨迹的位置修正较低。
```

## 19.5 H0

输入纯背景和结构化干扰：

```text
不得出现NaN。
restore gate不能全开。
memory token不能全部相同。
```

## 19.6 梯度

一次Backward后：

```text
trajectory_correlation有梯度。
trajectory_mixer有梯度。
trajectory_memory有梯度。
restore模块有梯度。
```

禁止：

```text
Global模块梯度长期为0。
```

---

# 20. 计算预算

第一版目标：

```text
参数量：
不超过当前Lite模型的1.35倍。

训练显存：
不超过当前Lite模型的1.50倍。

单次Forward：
不超过当前Lite模型的1.50倍时间。
```

如果Correlation Volume显存过高：

优先措施：

1. q/k降到16或24维；
2. temporal lag从4个减少到3个；
3. frequency offset从7个减少到5个；
4. 分lag循环计算；
5. 使用checkpoint；

不要直接降低L3空间分辨率。

---

# 21. 验收标准

## 结构有效性

- [ ] Global分支在L3上工作；
- [ ] 能处理跨频率轨迹；
- [ ] Memory不是固定全局平均池化；
- [ ] Global信息恢复到L3和L2；
- [ ] 关系门控使用证据、不确定性和一致度；
- [ ] 全局残差不是零初始化阻断；
- [ ] 旧Lite模型保持不变。

## 训练有效性

- [ ] 所有Global模块获得非零梯度；
- [ ] Memory Token没有明显塌缩；
- [ ] Offset没有长期饱和在边界；
- [ ] Restore correction/local ratio处于稳定小范围；
- [ ] Local F1和Final F1均可记录；
- [ ] Full优于No-Global推理消融。

## 性能有效性

相同训练预算下至少满足以下两项：

- [ ] Anchor Exact F1提升不低于0.015；
- [ ] ±1 bin F1提升不低于0.015；
- [ ] H0 Sample FAR不恶化；
- [ ] 中断场景Recall明显提升；
- [ ] 2–5 Hz漂移样本F1明显提升；
- [ ] Final-Local F1增益稳定为正。

如果Full和No-Global差异小于0.005：

```text
不得继续增加模块。
应回查offset、memory和restore是否真正参与。
```

---

# 22. 不允许的实现方式

禁止：

1. 直接把当前TemporalConvSSM换成更大的Transformer，却仍然只在L5处理固定频率。
2. 直接引入完整VMamba Backbone替换NRE。
3. 只在bottleneck增加更多Attention。
4. 将Local和Global简单concat后交给3×3卷积。
5. 引入大量Token和复杂Hungarian匹配。
6. 同时增加多个结构损失，导致无法判断结构收益。
7. 删除当前Baseline或覆盖原配置。
8. 未运行测试就声称模块有效。
9. 使用未经验证的第三方CUDA算子作为必需依赖。
10. 把2–5 Hz轨迹变化错误写成所有Observed轨迹严格限制在2–5 Hz。

---

# 23. Claude Code执行要求

实现前先返回：

1. 当前Git SHA；
2. 当前模型参数量；
3. 当前Forward输入输出Shape；
4. 当前L1–L5 Shape；
5. 当前Loss配置；
6. 当前训练配置入口；
7. 当前可复用模块清单；
8. 预计新增参数量和显存。

完成后必须返回：

1. 最新Git SHA；
2. 每个Commit标题；
3. 新增和修改文件；
4. 新模型完整结构打印；
5. 每级Feature Shape；
6. Correlation Shape；
7. Memory Token Shape；
8. Restore后的L3/L2 Shape；
9. 参数量；
10. FLOPs或MACs；
11. 单次Forward耗时；
12. 峰值显存；
13. 所有单元测试真实输出；
14. 恒频、漂移、中断和H0合成测试结果；
15. Offset统计；
16. Memory Token使用统计；
17. Restore Gate四状态统计；
18. 各模块梯度范数；
19. Baseline与新模型5-epoch对比；
20. No Alignment/No Memory/No Restore消融；
21. 未完成项；
22. 新依赖和许可证。

不得只回复：

```text
已完成。
```

不得声称未实际执行的测试已经通过。

---

# 24. 主要参考文献

[R1] Yang et al., **Efficiency Follows Global-Local Decoupling**, CVPR 2026.

[R2] Huang et al., **Fast Spatial Tracking with Visual Geometry Transformer**, CVPR 2026.

[R3] Fang et al., **Beyond Static Frames: Temporal Aggregate-and-Restore Vision Transformer for Human Pose Estimation**, CVPR 2026.

[R4] Zhou et al., **MVSSM: Motion-aware Visual State Space Model for Efficient Video Deblurring**, CVPR Findings 2026.

[R5] Liu et al., **DefMamba: Deformable Visual State Space Model**, CVPR 2025.

[R6] Kim et al., **Learning Correlation Structures for Vision Transformers**, CVPR 2024.

[R7] Shi, **TransNeXt: Robust Foveal Visual Perception for Vision Transformers**, CVPR 2024.

[R8] Hatamizadeh and Kautz, **MambaVision: A Hybrid Mamba-Transformer Vision Backbone**, CVPR 2025.

[R9] Yu and Wang, **MambaOut: Do We Really Need Mamba for Vision?**, CVPR 2025.

[R10] Liu et al., **VMamba: Visual State Space Model**, NeurIPS 2024.

---

# 25. 最终设计摘要

本轮升级不是：

```text
再增加一个更大的Global模块。
```

而是：

```text
在可保留2–5 Hz漂移和短中断的L3分辨率上，
显式构建跨时间、跨邻近频率的轨迹相关；
将相关轨迹压缩为紧凑全局记忆；
再根据局部证据、不确定性和局部—全局一致性，
把全局轨迹信息有界恢复到高分辨率局部网格。
```

最终核心：

\[
\boxed{
\text{Correlation}
+
\text{Alignment}
+
\text{Memory}
+
\text{Relation-Gated Restore}
}
\]

这比单纯将CNN替换成Transformer或Mamba更符合当前线谱数据的物理结构和已观察到的训练瓶颈。
