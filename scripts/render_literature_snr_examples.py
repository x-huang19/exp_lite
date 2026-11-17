#!/usr/bin/env python
"""Bounded single-line examples on the current v4 generator, calibrated in 1 Hz."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from src.data.preprocess.spec_augment import generate_spec_v4_mainline
from src.loss.trajectory_correlation_loss import target_track
from scripts.plot_motion_training_examples import fullwidth


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def snr1hz(meta,base_noise,ratio):
    target=target_track(meta);weak=np.asarray(target['weak'],bool)
    assert weak.sum()==32 and np.asarray(target['active'])[weak].all()
    noise=base_noise*np.sqrt(meta['noise_power']/np.mean(base_noise**2))
    noise_frame=np.mean(noise.reshape(256,2000)**2,axis=1)[weak]
    target_power=noise_frame*10**(np.asarray(target['weak_snr_db'],dtype=float)[weak]/10.)
    return ratio(float(target_power.sum()),float((noise_frame/1000).sum()))


def generate(variant,snr,track,base_noise):
    return generate_spec_v4_mainline(snr=float(snr),variant=variant,seed=26111701,split='review',
        scene_id='literature_snr_review',n_freq=256,n_frames=256,sample_rate=2000,
        frame_length_ms=1000,frame_shift_ms=1000,fade_frames=(32,),fade_db=(6.,),
        neighbor_spacing_hz=(4.,),neighbor_delta_db=12.,background_boost_db=0.,
        external_background=base_noise,injected_tracks=[track],dynamics_version='compact_motion_v1',
        motion_fade_fraction=0.,motion_evidence={'background_type':'white','neighbor_side':'balanced'})


def axis_common(ax):
    ax.set_xlim(80,140);ax.set_ylim(0,256)
    ax.set_xlabel(fullwidth('频率 (Hz)'));ax.set_ylabel(fullwidth('时间 (s)'))
    for tick in ax.get_xticklabels()+ax.get_yticklabels():tick.set_fontfamily('DejaVu Sans')


def main(out,font,query3d):
    sys.path.insert(0,str(query3d/'src'))
    from query3d.simulation.snr import target_snr_db_from_power
    font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False;torch.set_num_threads(1)
    times=np.arange(256,dtype=np.float64)
    track=110.+.75*np.sin(2*np.pi*times/256.)
    base_noise=np.random.default_rng(26111702).normal(size=256*2000)
    pilot=generate('B',-20.,track,base_noise)
    reference=snr1hz(pilot[2],base_noise,target_snr_db_from_power)
    targets=(-6.,-3.,0.,3.,6.)
    examples=[]
    for target in targets:
        noise_setting=-20.+target-reference
        spec,label,meta=generate('B',noise_setting,track,base_noise)
        actual=snr1hz(meta,base_noise,target_snr_db_from_power)
        assert abs(actual-target)<1e-3,(target,actual)
        examples.append((target,noise_setting,spec,label,meta,actual))
    mid=next(x for x in examples if x[0]==0.)
    variants={name:generate(name,mid[1],track,base_noise) for name in ('A','B','C','D','H0')}
    assert np.array_equal(variants['B'][0],mid[2]) and np.array_equal(variants['B'][1],mid[3])
    assert abs(snr1hz(variants['C'][2],base_noise,target_snr_db_from_power))<1e-3
    starts={(v[2]['fade_start_frame'],v[2]['fade_end_frame']) for v in variants.values()}
    assert len(starts)==1
    fig,axs=plt.subplots(len(examples),2,figsize=(14,19))
    fig.suptitle(fullwidth('单线仿真：目标弱段 1 Hz 信噪比（同一轨迹与基础噪声）'),fontsize=16,y=.995)
    for row,(target,setting,spec,label,meta,actual) in enumerate(examples):
        db=20*np.log10(np.maximum(spec,1e-10));lo,hi=np.percentile(db,[1,99.7])
        image=axs[row,0].imshow(db,origin='lower',aspect='auto',extent=(-.5,255.5,0,256),cmap='jet',vmin=lo,vmax=hi,interpolation='nearest')
        axs[row,1].imshow(label,origin='lower',aspect='auto',extent=(-.5,255.5,0,256),
                          cmap=ListedColormap(['#153b70','#ffe22b']),vmin=0,vmax=1,interpolation='nearest')
        start,end=meta['fade_start_frame'],meta['fade_end_frame']
        for ax in axs[row]:
            axis_common(ax);ax.axhline(start,color='white',linestyle='--',linewidth=.8);ax.axhline(end,color='white',linestyle='--',linewidth=.8)
        name='压力' if target==-6. else '示例'
        axs[row,0].set_title(fullwidth(f'{name}：弱段 1 Hz SNR {actual:+.1f} dB，输入'),fontsize=10)
        axs[row,1].set_title(fullwidth(f'二值标签：黄=正，蓝=负；场景名义 SNR {setting:+.1f} dB'),fontsize=10)
        bar=fig.colorbar(image,ax=axs[row,0],fraction=.035,pad=.02);bar.set_label(fullwidth('幅值 dB'),fontsize=8)
        for tick in bar.ax.get_yticklabels():tick.set_fontfamily('DejaVu Sans');tick.set_fontsize(7)
    fig.text(.5,.012,fullwidth('逐行色标独立；白虚线为弱段边界。1 Hz 为目标线总功率 / 1 Hz 白噪，不含邻线。'),ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.03,1,.98));fig.savefig(out/'snr_1hz_typical_examples.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,10))
    fig.suptitle(fullwidth('同一母场景：弱段 0 dB 参考下的四种源状态'),fontsize=15)
    all_db=np.concatenate([20*np.log10(np.maximum(variants[v][0].ravel(),1e-10)) for v in ('A','B','C','D')])
    lo,hi=np.percentile(all_db,[1,99.7]);titles={'A':'清晰目标','B':'弱化目标','C':'弱目标 + 强邻线（压力）','D':'真实停发'}
    for ax,name in zip(axs.flat,('A','B','C','D')):
        spec,label,meta=variants[name];db=20*np.log10(np.maximum(spec,1e-10))
        im=ax.imshow(db,origin='lower',aspect='auto',extent=(-.5,255.5,0,256),cmap='jet',vmin=lo,vmax=hi,interpolation='nearest')
        axis_common(ax);t=np.arange(256)+.5
        for line in meta['line_tracks']:
            freq=np.floor(np.asarray(line['f_emit_hz']));active=np.asarray(line['active'],bool)&~np.asarray(line['unknown'],bool)&~np.asarray(line['boundary'],bool)
            ax.scatter(freq[active],t[active],s=3,c='white' if line['role']=='target' else '#ff4db5',marker='s',linewidths=0)
            off=np.asarray(line['true_off'],bool)
            if off.any():ax.plot(freq[off],t[off],color='#00ffff',linestyle='--',linewidth=1.5)
        ax.axhline(meta['fade_start_frame'],color='white',linestyle='--',linewidth=.7)
        ax.axhline(meta['fade_end_frame'],color='white',linestyle='--',linewidth=.7)
        ax.set_title(fullwidth(titles[name]),fontsize=11)
    fig.text(.5,.045,fullwidth('白点是目标正标签；粉色是邻线正标签；青色虚线是停发参考轨迹，不是正标签。'),ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,.91,.95));bar=fig.colorbar(im,cax=fig.add_axes([.925,.23,.015,.58]));bar.set_label(fullwidth('幅值 dB'))
    for tick in bar.ax.get_yticklabels():tick.set_fontfamily('DejaVu Sans')
    fig.savefig(out/'snr_0db_paired_events.png',dpi=170);plt.close(fig)
    records=[{'requested_weak_1hz_db':t,'realized_weak_1hz_db':actual,'scene_prefade_nominal_db':setting,
              'weak_start':int(meta['fade_start_frame']),'weak_end':int(meta['fade_end_frame']),
              'weak_attenuation_db':meta['fade_db'],'noise_power_full':meta['background_power'],
              'positive_pixels':int(label.sum())} for t,setting,spec,label,meta,actual in examples]
    result={'state':'complete','input':'existing generate_spec_v4_mainline, injected one-line trajectory and seeded white noise',
            'samples':records,'seed':26111701,'noise_seed':26111702,'background_boost_db':0.,
            'track_hz':'110 + 0.75 sin(2 pi t/256)','weak_duration_s':32,'weak_attenuation_db':6.,
            'neighbor_example':'4 Hz offset, 12 dB above unweakened target, 18 dB above weakened target; illustrative pressure',
            'white_noise_one_sided_bandwidth_hz':1000.,'snr_definition':'active weakened target total power / 1Hz equivalent white noise power, ratio of sums',
            'note':'review examples; not current training sample, not a new training config; numerical values not natural prevalence or measured field data',
            'query3d_snr_sha256':digest(query3d/'src/query3d/simulation/snr.py')}
    with (out/'metadata.json').open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
