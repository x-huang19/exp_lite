# 黄海实测频率响应与强弱近邻案例

整理日期为 2026-12-05。黄海 D47 使用已归档的阵列功率，另附 `exp_lite` 先前审阅的五份大连单通道录音案例。两批材料分别保留录音标识、时钟和读数口径。可复核的证据与校验摘要见 [案例索引](cases.json)。

## 黄海 D47 阵列功率

D47 是 2023 年 7 月黄海海试的 20 分钟片段，原记录为 32 阵元、31.25 kHz。缓存是 50–305 Hz 的线性波束功率，频率格距 1 Hz，帧来自约 4.194 秒 Hamming 窗、2.097 秒帧移。下列时刻相对 D47 片段起点 1998.586 秒。用原生坐标选择帧和波束，先平均线性功率，再取 dB。[海试参数](/gpfs/home/huangxian/cds/paper/3d_query-writing/main.tex:551) · [功率缓存和坐标说明](/gpfs/home/huangxian/cds/3d_query/docs/paper/m63_dalian_fields_20261106/README.md)

| 案例 | 取数范围 | 可复核读数 |
| --- | --- | --- |
| W21 强弱近邻 | 第 252–274 帧，528.482–574.620 秒，取最接近 52° 的 51.945° 波束 | 256/259 Hz 峰距 **3 Hz**，256 Hz 强 **5.50 dB**，中间谷底比弱峰低 **8.03 dB**。259/262 Hz 同样相距 3 Hz，262 Hz 强 5.18 dB。 |
| 末分钟 246 Hz 频率响应 | 第 544–572 帧，1140.851–1199.571 秒，取最接近 128° 的 127.757° 波束 | 246 Hz 峰两侧的半功率交点约为 **245.323、246.661 Hz**，全宽约 **1.34 Hz**。交点在原生 1 Hz 功率格上做线性插值，含背景。 |
| 同段 246 Hz 方位响应 | 同样 29 帧，固定 246 Hz，沿 100–160° 查方位峰 | 峰在 125.651°，半功率交点约 119.679° 和 131.663°，方位全宽约 **11.98°**。这是以度为单位的波束宽度。 |

同一 127.757° 波束内，1153.434 秒和 1174.405 秒的谱峰均在 246 Hz，含背景的半功率全宽分别为 **1.14 和 2.14 Hz**，峰顶相对侧带中位底分别为 13.49 和 7.28 dB。1140.851 秒的同一口径读到 **6.54 Hz**，该半高区域同时含 246 和 249 Hz 两个峰，应归为混合响应。单帧案例保留各自的峰底差和半高区峰数。

W21 的 256/259 Hz 是同一波束、同一约 46 秒跨度内的平均谱峰对。另一次逐频核对显示，在 49.839° 的 W21 平均谱上，补充材料采用的 290 Hz 具有方位观测用途，290 Hz 处的频率读数低于相邻的 289 Hz。案例索引保存两种切片的相对功率，便于区分频率局部峰和固定频格上的方位响应。原始参考是人工方位标注，逐频声源身份和逐帧可分辨性留作未知。[黄海 W21 与末分钟复核](/gpfs/home/huangxian/cds/paper/3d_query-writing/supplement.tex:367) · [末分钟原方位图](/gpfs/home/huangxian/cds/paper/3d_query-writing/figures/yellow_sea_t3_bearing_response.pdf)

## 此前的大连单通道录音案例

`boat1.wav`、`boat2.wav`、`ship1.wav`、`ship2.wav` 和 `ship3.wav` 均为 31,250 Hz 单通道，原文件 SHA-256 已重核。海域和逐样点对应关系目前无法与 D47 核对。它们沿用旧任务的“大连录音”名称。以下时刻相对各 WAV 起点，数值来自接收混合谱。[原始 WAV 校验索引](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dalian-spacing-audit-20261119/inputs.sha256) · [旧观测数据卡](../../.trellis/tasks/archive/2026-11/11-19-measured-tonal-attribution/v2-data-card.md)

### 看峰顶位置接近时宽度怎样变

先抗混叠重采样到 2 kHz，再用 1 秒 Hann 窗、1 秒步长。以锚频两侧 4–8 Hz 的功率中位数作局部底，峰底差至少 10 dB，半高区需为单峰。半功率全宽按扣除局部底的半峰高计算。下表重读已归档的 135 Hz 和 158 Hz 锚段，选取相邻且峰位相同或很接近的一窄一宽两个窗。

| 录音和窗范围（秒） | 峰顶位置（Hz） | 半功率全宽（Hz） |
| --- | ---: | ---: |
| `ship1.wav`，178–179 | 135.75 | 1.56 |
| `ship1.wav`，179–180 | 135.75 | 2.20 |
| `ship2.wav`，88–89 | 158.00 | 2.20 |
| `ship2.wav`，89–90 | 157.94 | 1.40 |

两个锚段原审计分别有 202/872 和 181/662 个可测窗，其中 26 和 32 个窗宽度至少 2 Hz。表内是混合谱外观的例子。相邻分量、窗内变化和背景都能影响宽度，单个辐射分量的固有线宽仍未知。[原峰宽审计](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/measured-attribution-v2-20261119/measurement.json) · [复算入口](../../scripts/audit_measured_tonal_attribution.py)

### 看强弱峰靠近时短窗还能否分辨

| 原声和时段 | 4 秒窗的近邻峰 | 1 秒窗双峰支持 |
| --- | --- | --- |
| `ship2.wav`，176–196 秒 | 105.25 / 107.00 Hz，事件内峰距中位 2.00 Hz，绝对峰顶差中位 **11.30 dB** | 2/20 |
| `ship2.wav`，216–228 秒 | 190.75 / 193.00 Hz，事件内峰距中位 2.25 Hz，绝对峰顶差中位 7.19 dB | 0/12 |
| `ship3.wav`，160–172 秒 | 110.00 / 112.25 Hz，事件内峰距中位 2.00 Hz，绝对峰顶差中位 3.79 dB | 4/12 |

峰位、峰距、峰顶差分别按事件内长窗取中位数。另一个紧邻实例是 `ship2.wav` 的 **211.0 秒**。固定同一中心时刻，在 189.5–194.1 Hz 内，1 秒窗只读到一个 192.53 Hz 峰，4 秒窗可读到 191.14 和 193.13 Hz 两个峰。窗长变化帮助看见频峰，也改变时间平均范围。两种窗的零填充读数间距都为 0.015625 Hz，实际分辨能力仍由窗及信号决定。原对照图右侧是该实录切片，左侧是理想双音示意。[原近邻事件表](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/dalian-spacing-audit-20261119/events.csv) · [211 秒同中心窗长对照](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/nearby-tones-physics-20261124a/nearby-tones.pdf) · [大连近邻案例图册](/gpfs/home/huangxian/cds/exp_lite/runs/exp_lite_motion_correspondence/measured-query-cases-20261124a/measured-query-cases.pdf)

## 回读

仓库收录精选案例、相对读数和源文件索引。原始波形、功率立方体和图件在各自的既有存储位置。案例用于观察和复算，近邻频峰及强弱读数均以所列频带和窗为准。

```sh
(cd evidence/yellow-sea-measured-cases-20261205 && sha256sum -c SHA256SUMS)
```
