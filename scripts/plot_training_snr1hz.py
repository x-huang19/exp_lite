#!/usr/bin/env python
"""Display both 1 Hz SNR estimates for the previously shown training event."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from scripts.plot_motion_training_examples import fullwidth


def main(source,metadata,font,out):
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    data=json.loads(source.read_text());meta=json.loads(metadata.read_text())
    row=next(x for x in data['rows'] if x['index']==meta['dataset_indices']['B'])
    time=np.arange(meta['event_start'],meta['event_end_exclusive'])+.5
    white=np.asarray(row['weak_snr_frame_db'])+30
    measured=np.asarray(row['periodogram_1hz_frame_snr_db'])
    assert len(time)==len(white)==len(measured)==row['weak_frames']
    fig,ax=plt.subplots(figsize=(11,5.4))
    ax.plot(time,white,'o-',color='#0072bd',linewidth=1.8,markersize=4,label=fullwidth('白噪全带功率换算为 1 Hz'))
    ax.plot(time,measured,'s-',color='#d95319',linewidth=1.7,markersize=4,label=fullwidth('纯噪声频谱估计的 1 Hz 等效噪声'))
    ax.axhline(row['white_1hz_snr_db'],color='#0072bd',linestyle='--',linewidth=1)
    ax.axhline(row['periodogram_1hz_snr_db'],color='#d95319',linestyle='--',linewidth=1)
    ax.set_title(fullwidth('示例弱目标：逐帧 1 Hz 信噪比（不含邻线干扰）'),fontsize=14)
    ax.set_xlabel(fullwidth('时间 (s)'));ax.set_ylabel(fullwidth('线谱功率 / 1 Hz 噪声 (dB)'))
    ax.grid(True,alpha=.25);ax.legend(loc='best',fontsize=9)
    for tick in ax.get_xticklabels()+ax.get_yticklabels():tick.set_fontfamily('DejaVu Sans')
    fig.text(.5,.025,fullwidth('虚线为事件内先累加线性功率、再求比的结果；单帧谱估计波动较大。'),ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(out,dpi=180);plt.close(fig)


if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
