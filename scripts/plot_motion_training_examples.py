#!/usr/bin/env python
"""Render actual v4 online-training examples and their source-state labels."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from src.callbacks.new_simulation_curriculum import NewSimulationCurriculumCallback
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.preprocess.spec_augment import extract_spectrogram
from src.loss.trajectory_correlation_loss import target_track

COLORS = {'line':'#32f77b', 'target':'#ffdb48', 'weak':'#00eaff',
          'background_neighbor':'#ff9838', 'true_off':'#ff4db5', 'ignored':'#e32424'}
TITLES = {'A':'A 清晰目标', 'B':'B 目标弱化', 'C':'C 弱目标 + 强邻线',
          'D':'D 目标真实停发', 'H0':'H0 纯背景'}


def fullwidth(text):
    """The available CJK fallback font lacks ASCII; use its full-width glyphs."""
    return ''.join(chr(ord(c)+0xfee0) if '!' <= c <= '~' else
                   '　' if c == ' ' else '・' if c == '·' else '－' if c == '–' else c for c in text)


def plot_labels(ax, sample):
    meta = sample.metadata
    gt, valid = sample.ground_truth[0].numpy(), sample.valid_mask[0].numpy()
    positive = np.zeros_like(gt, dtype=bool)
    for tr in meta['line_tracks']:
        t = np.arange(gt.shape[0]); f = np.asarray(tr['f_emit_hz'])
        bins = np.floor(f-float(meta.get('frequency_origin_hz',0))).astype(int)
        assert np.all((bins >= 0) & (bins < gt.shape[1]))
        known = np.asarray(tr['active'],bool) & ~np.asarray(tr['unknown'],bool)
        if tr['role'] == 'target': known &= ~np.asarray(tr['boundary'],bool)
        positive[t[known], bins[known]] = True
        weak = np.asarray(tr['weak'],bool)
        for name, selector in ((tr['role'],known & ~weak), ('weak',known & weak)):
            if selector.any():
                ax.scatter(bins[selector],t[selector]+.5,s=5.0,c=COLORS[name],marker='s',edgecolors='black',linewidths=.18,rasterized=True)
        off = np.asarray(tr['true_off'],bool)
        if off.any():
            ax.plot(bins[off],t[off]+.5,color=COLORS['true_off'],linewidth=1.7,linestyle='--')
            ax.scatter(bins[off],t[off]+.5,s=11,c=COLORS['true_off'],marker='x',linewidths=.7)
        boundary = np.asarray(tr['boundary'],bool) | np.asarray(tr['unknown'],bool)
        ignored = boundary & (valid[t,bins] < .5)
        if ignored.any(): ax.scatter(bins[ignored],t[ignored]+.5,s=19,c=COLORS['ignored'],marker='x',linewidths=.8)
    assert np.array_equal(positive,gt > .5), meta['sample_id']


def axes(ax, sample, limits=None, annotated=False, contrast=None):
    data = sample.network_input[0].numpy()
    picture=ax.imshow(20*np.log10(np.maximum(data,1e-10)),origin='lower',aspect='auto',
              extent=(-.5,255.5,0,256),cmap='jet',vmin=contrast[0],vmax=contrast[1],interpolation='nearest')
    if annotated: plot_labels(ax,sample)
    if limits:
        ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1])
    else:
        ax.set_xlim(0,255);ax.set_ylim(0,256)
    ax.set_xlabel(fullwidth('频率 (Hz)'));ax.set_ylabel(fullwidth('时间 (s)'))
    ax.tick_params(labelsize=8)
    for tick in ax.get_xticklabels()+ax.get_yticklabels(): tick.set_fontfamily('DejaVu Sans')
    return picture


def colorbar(fig, picture, rect):
    bar=fig.colorbar(picture,cax=fig.add_axes(rect))
    bar.set_label(fullwidth('频谱幅值 (dB)'))
    for tick in bar.ax.get_yticklabels(): tick.set_fontfamily('DejaVu Sans')


def grid_control(out):
    frequency=118.75;seconds=16;sample_rate=2000
    t=np.arange(seconds*sample_rate,dtype=float)/sample_rate
    tone=np.cos(2*np.pi*frequency*t).astype(np.float32)
    spectrum=extract_spectrogram(tone,sample_rate,1000,1000,256)
    assert spectrum.shape==(seconds,256) and int(np.argmax(spectrum[0]))==119
    magnitude=20*np.log10(np.maximum(spectrum,1e-10));vmax=float(magnitude.max())
    label=np.zeros_like(spectrum);label[:,int(np.floor(frequency))]=1
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    fig.suptitle(fullwidth('受控无噪单频：频谱峰值与当前标签网格'),fontsize=15)
    img=axs[0].imshow(magnitude,origin='lower',aspect='auto',extent=(-.5,255.5,0,seconds),
                      cmap='jet',vmin=vmax-60,vmax=vmax,interpolation='nearest')
    axs[1].imshow(label,origin='lower',aspect='auto',extent=(-.5,255.5,0,seconds),
                  cmap=ListedColormap(['#163d73','#ffe230']),vmin=0,vmax=1,interpolation='nearest')
    for ax in axs:
        ax.set_xlim(114.5,122.5);ax.set_ylim(0,seconds)
        ax.set_xlabel(fullwidth('频率 (Hz)'));ax.set_ylabel(fullwidth('时间 (s)'))
        ax.axvline(frequency,color='#ff4db5',linestyle='--',linewidth=1.5)
        for tick in ax.get_xticklabels()+ax.get_yticklabels():tick.set_fontfamily('DejaVu Sans')
    axs[0].set_title(fullwidth('单频输入：峰值 119 Hz'));axs[1].set_title(fullwidth('二值标签：向下取整至 118 Hz'))
    legend=[Line2D([0],[0],color='#ff4db5',linestyle='--',label=fullwidth('真实频率 118.75 Hz')),
            Line2D([0],[0],color='#ffe230',linewidth=5,label=fullwidth('正标签；其余为负标签'))]
    fig.legend(handles=legend,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.005))
    fig.text(.5,.09,fullwidth('控制例子：1 秒窗、1 Hz 网格、Hann 窗；无噪声、无线邻、无模型预测。'),ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.15,.92,.94));colorbar(fig,img,[.935,.22,.015,.63])
    fig.savefig(out/'frequency_label_grid_control.png',dpi=180);plt.close(fig)


def main(config, out, font):
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    torch.set_num_threads(1)
    cfg = OmegaConf.load(config);dc=instantiate(cfg.data.dataset)
    ds=DatasetOnlineGenerate(dc,[],dataset_role='train');ds.set_epoch(26)
    _,snr,mixed=NewSimulationCurriculumCallback._stage(cfg,26)
    dc.random_snr=bool(mixed);dc.snr=-int(snr);dc.snr_range=[-28,-19]
    assert dc.random_snr and len(ds)==5400
    # Fixed selection by generated source-state duration, not appearance or predictions.
    for block in range(540):
        probe=ds[block*10+3]
        if probe.metadata['fade_frames'] >= 8: break
    else: raise RuntimeError('no weak event of at least eight frames')
    samples={v:ds[block*10+j] for v,j in [('A',0),('B',3),('C',5),('D',7),('H0',8)]}
    assert block == 5 and [samples[v].metadata['variant'] for v in samples] == list(samples)
    assert len({samples[v].metadata['pair_id'] for v in ('A','B','C','D')}) == 1
    target=target_track(samples['B'].metadata); weak=np.asarray(target['weak'],bool)
    off=np.asarray(target_track(samples['D'].metadata)['true_off'],bool)
    assert np.array_equal(weak,off) and weak.sum()>=8 and (samples['H0'].ground_truth == 0).all()
    for sample in samples.values():
        assert sample.metadata['epoch']==26 and sample.metadata['motion_evidence']['background_type']=='white'
    scales=np.concatenate([20*np.log10(np.maximum(samples[v].network_input.numpy().ravel(),1e-10)) for v in samples])
    contrast=np.percentile(scales,[1,99.7]);event=np.flatnonzero(weak)
    centers=np.asarray(target['f_emit_hz'])[event]; fmid=float(np.median(centers))
    lim=((max(0,fmid-18),min(255,fmid+18)),(max(0,int(event[0])-15),min(255,int(event[-1])+15)))
    legend=[Line2D([0],[0],color=COLORS['line'],marker='s',linestyle='',markersize=5,label=fullwidth('其他活动线：正标签')),
            Line2D([0],[0],color=COLORS['target'],marker='s',linestyle='',markersize=5,label=fullwidth('目标活动：正标签')),
            Line2D([0],[0],color=COLORS['weak'],marker='s',linestyle='',markersize=5,label=fullwidth('弱目标：正标签')),
            Line2D([0],[0],color=COLORS['background_neighbor'],marker='s',linestyle='',markersize=5,label=fullwidth('强邻线：正标签')),
            Line2D([0],[0],color=COLORS['true_off'],linestyle='--',marker='x',markersize=4,label=fullwidth('真实停发参考轨迹：非正标签')),
            Line2D([0],[0],color=COLORS['ignored'],marker='x',linestyle='',markersize=5,label=fullwidth('忽略边界：无效像素'))]
    fig,axs=plt.subplots(5,2,figsize=(15,21),constrained_layout=False)
    fig.suptitle(fullwidth('实际仿真训练样本：输入时频图与标签  |  第 27 轮，训练索引 50–58'),fontsize=17,y=.994)
    for row,(variant,sample) in enumerate(samples.items()):
        for col in range(2):
            picture=axes(axs[row,col],sample,annotated=bool(col),contrast=contrast)
            snr_label = (f"背景名义标尺 {sample.metadata['snr']:.0f} dB（无信号）" if variant == 'H0'
                         else f"请求总信噪比 {sample.metadata['snr']:.0f} dB")
            axs[row,col].set_title(fullwidth(f"{TITLES[variant]}  ·  索引 {sample.metadata['dataset_index']}  ·  {snr_label}  |  {'标签叠加' if col else '原始输入'}"),fontsize=10)
    fig.legend(handles=legend,loc='lower center',ncol=3,fontsize=9,frameon=False,bbox_to_anchor=(.5,.006))
    fig.text(.5,.035,fullwidth('颜色为频谱幅值 dB（统一色标）；类别色仅为讲解，实际像素标签为二值。H0 含背景增强。'),ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,.94,.98));colorbar(fig,picture,[.953,.18,.012,.66]);fig.savefig(out/'training_examples_overview.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(13,10))
    fig.suptitle(fullwidth('同一训练母场景：弱化与停发事件局部放大'),fontsize=16)
    for ax,variant in zip(axs.flat,('A','B','C','D')):
        picture=axes(ax,samples[variant],limits=lim,annotated=True,contrast=contrast)
        ax.set_title(fullwidth(TITLES[variant]),fontsize=12)
        ax.axhspan(event[0],event[-1]+1,color='#70d6ff',alpha=.10)
    fig.legend(handles=legend,loc='lower center',ncol=3,fontsize=9,frameon=False,bbox_to_anchor=(.5,.015))
    fig.text(.5,.075,fullwidth(f'浅蓝区域为事件窗 {event[0]}–{event[-1]+1} s；粉色仅表示停发参考轨迹，不是正标签。'),ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.11,.93,.95));colorbar(fig,picture,[.945,.22,.014,.60]);fig.savefig(out/'training_examples_zoom.png',dpi=180);plt.close(fig)
    grid_control(out)
    metadata={'epoch_index':26,'display_epoch':27,'selection':'first training quartet with weak duration >=8 frames, ascending index',
              'block':block,'dataset_indices':{v:s.metadata['dataset_index'] for v,s in samples.items()},
              'sample_ids':{v:s.metadata['sample_id'] for v,s in samples.items()},
              'requested_snr_db':{v:s.metadata['snr'] for v,s in samples.items()},
              'event_start':int(event[0]),'event_end_exclusive':int(event[-1]+1),
              'label_positive_pixels':{v:int(s.ground_truth.sum()) for v,s in samples.items()},
              'invalid_pixels':{v:int((s.valid_mask<.5).sum()) for v,s in samples.items()},
              'data':'training generator reconstruction; raw spectrogram, no model forward',
              'display_db_percentiles':[float(v) for v in contrast], 'colormap':'jet (MATLAB traditional)',
              'color_note':'source categories are visual annotations; segmentation ground truth is binary'}
    with (out/'metadata.json').open('x') as f:json.dump(metadata,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps(metadata,ensure_ascii=False,indent=2))


if __name__ == '__main__': main(*(Path(x).resolve() for x in sys.argv[1:]))
