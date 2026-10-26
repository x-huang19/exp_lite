#!/usr/bin/env python
"""Frozen p15/p20 input-to-L3 audit. All neural features are reused from cache."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from src.module.PGLGNet import PhysicsInputAdapter
from src.loss.trajectory_correlation_loss import target_track
from src.experiments.run_artifacts import write_json_atomic

LEVELS={'input':(1,1),'entry':(1,1),'L1':(1,1),'L2':(2,1),'L3':(4,2)}
LAGS=(4,8,16,32)
EPS=1e-6


def write(path,obj):write_json_atomic(str(path),obj)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_physical(feature,times,frequencies,stride,origin=0.):
    """Grid anchor (0,0), align_corners=True; never treat padded values as data."""
    t=torch.as_tensor(times,dtype=torch.float32)/stride[0]
    f=(torch.as_tensor(frequencies,dtype=torch.float32)-origin)/stride[1]
    nt,nf=feature.shape[-2:]
    valid=(t>=0)&(t<=nt-1)&(f>=0)&(f<=nf-1)
    grid=torch.stack([2*f/max(1,nf-1)-1,2*t/max(1,nt-1)-1],-1)[None,None]
    values=F.grid_sample(feature[None].float(),grid,mode='bilinear',padding_mode='zeros',align_corners=True)[0,:,0]
    return values,valid


def descriptor(feature,time,frequency,stride,origin):
    values,valid=sample_physical(feature,[time]*5,np.asarray([-2,-1,0,1,2])+frequency,stride,origin)
    if not valid.all() or values.norm()<1e-12:return None
    return values.flatten()/values.norm()


def stable(lag_rows):
    return bool(len(lag_rows)==4 and np.mean([r['margin'] for r in lag_rows])>EPS
            and sum(r['margin']>EPS for r in lag_rows)>=3)


def response(delta,baseline,meta,events,stride):
    # Common physical domain: all four cached levels can represent these points.
    ts,fs=torch.meshgrid(torch.arange(253),torch.arange(255),indexing='ij')
    values,valid=sample_physical(delta,ts.flatten(),fs.flatten(),stride)
    assert valid.all()
    energy=values.square().sum(0).reshape(253,255)
    b,_=sample_physical(baseline,ts.flatten(),fs.flatten(),stride)
    total=float(energy.sum());base=float(b.square().sum())
    tr=target_track(meta);freq=torch.as_tensor(np.asarray(tr['f_emit_hz'])[:253])[:,None]
    distance=(fs-freq).abs();time=torch.arange(253)[:,None]
    core=(time>=int(events[0]))&(time<=int(events[-1]))&(distance<=2)
    expanded=(time>=max(0,int(events[0])-4))&(time<=int(events[-1])+4)&(distance<=4)
    band=(distance<=2);profile=(energy*band).sum(1)
    center=float((torch.arange(253)*profile).sum()/profile.sum()) if profile.sum()>0 else None
    spread=float((((torch.arange(253)-center).square()*profile).sum()/profile.sum()).sqrt()) if center is not None else None
    row={'relative_delta_norm':(total/max(base,1e-30))**.5,'total_delta_energy':total,
         'core_fraction':float(energy[core].sum())/total if total else None,
         'surround_fraction':float(energy[expanded&~core].sum())/total if total else None,
         'far_fraction':float(energy[~expanded].sum())/total if total else None,
         'target_band_time_center':center,'target_band_time_sigma':spread,
         'target_band_event_fraction':float(profile[int(events[0]):int(events[-1])+1].sum()/profile.sum()) if profile.sum()>0 else None}
    return row,energy,profile


def path_scores(level_features,metadata,events,source_metadata,stride):
    tr=target_track(metadata);base=target_track(source_metadata['B']);origin=float(metadata.get('frequency_origin_hz',0))
    freq=np.asarray(tr['f_emit_hz']);neighbors=[t for t in metadata['line_tracks'] if t.get('role')=='background_neighbor']
    rows=[]
    for q in events:
        if tr['unknown'][q] or tr['boundary'][q] or not tr['active'][q]:continue
        query=descriptor(level_features,int(q),float(freq[q]),stride,origin)
        if query is None:continue
        for lag in LAGS:
            s=int(q+lag)
            if s>=len(freq) or base['weak'][s]:continue
            # Shared source set, including known D boundary exclusions.
            good=True
            for variant,meta in source_metadata.items():
                track=target_track(meta)
                if not track['active'][s] or track['unknown'][s] or track['boundary'][s]:good=False
            if not good:continue
            frequencies={'same':float(freq[s]),'fixed':float(freq[q]),'mirrored':float(2*freq[q]-freq[s])}
            if neighbors:
                n=neighbors[0]
                if n['active'][s] and not n['unknown'][s] and not n['boundary'][s]:frequencies['neighbor']=float(n['f_emit_hz'][s])
            scores={};representatives={};nearest={}
            for kind,f in frequencies.items():
                vector=descriptor(level_features,s,f,stride,origin)
                if vector is not None:scores[kind]=float(query@vector)
                ti=s/stride[0];fi=(f-origin)/stride[1]
                nearest[kind]={'time_index_floor':int(np.floor(ti)),'frequency_index_floor':int(np.floor(fi)),
                               'time_fraction':float(ti%1),'frequency_fraction':float(fi%1)}
                # Also expose nearest lower cell score, never select it as a replacement.
                v=descriptor(level_features,int(np.floor(ti))*stride[0],int(np.floor(fi))*stride[1]+origin,stride,origin)
                if v is not None:representatives[kind]=float(query@v)
            if 'same' not in scores or len(scores)<2:continue
            strongest=max((v,k) for k,v in scores.items() if k!='same')
            rows.append({'frame':int(q),'source':s,'lag':lag,'scores':scores,'margin':scores['same']-strongest[0],
                         'strongest_control':strongest[1],'candidate_hz':frequencies,'grid_coordinates':nearest,
                         'lower_cell_scores_not_used':representatives,
                         'identical_to_same':[k for k,f in frequencies.items() if k!='same' and abs(f-frequencies['same'])<1e-9],
                         'overlapping_descriptor_windows':[k for k,f in frequencies.items() if k!='same' and abs(f-frequencies['same'])<=4]})
    return rows


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',required=True,type=Path);p.add_argument('--report-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);cohort=a.cohort;parent=cohort/'mechanism_validation_20261024';out=parent/'input_l3_audit'
    out.mkdir(exist_ok=True)
    if a.report_only:
        cache=torch.load(out/'analysis_cache.pt',map_location='cpu')
        report(out,cache['result'],cache['plots'])
        return
    if (out/'result.json').exists():raise FileExistsError('audit exists; reuse existing scores')
    protocol=json.loads((out/'protocol.json').read_text())
    for path,h in protocol['input_files'].items():assert digest(path)==h,path
    selection=json.loads((parent/'selection.json').read_text())
    pairs=[x for x in selection['selected'] if x['pair_id'].endswith((':p15',':p20'))]
    adapter=PhysicsInputAdapter(True,'raw_plus_equalized',True).eval()
    all_response=[];all_paths=[];summaries=[];plot_data={};missing=[]
    for chosen in pairs:
        pid=chosen['pair_id'];name=chosen['samples']['C']['batch']
        batch=torch.load(cohort/'evaluation_20261024/along/cache/validation'/name,map_location='cpu')
        cache=torch.load(parent/'batches'/name,map_location='cpu')['features']
        entry=adapter(batch['network_input']);assert torch.equal(entry[:,:1],batch['network_input'])
        _,skips=cache['decoder'];features={};metas={}
        for variant,ref in chosen['samples'].items():
            i=ref['index'];metas[variant]=batch['metadata'][i]
            features[variant]={'input':batch['network_input'][i],'entry':entry[i],
                               'L1':skips[3][i],'L2':skips[2][i],'L3':cache['l3'][i]}
        pair_index=int(pid.split(':p')[-1]);ai=pair_index*5;aname=f'{ai//4:04d}.pt';abatch=torch.load(cohort/'evaluation_20261024/along/cache/validation'/aname,map_location='cpu');index=ai%4
        assert abatch['metadata'][index]['pair_id']==pid and abatch['metadata'][index]['variant']=='A'
        metas['A']=abatch['metadata'][index];ae=adapter(abatch['network_input']);assert torch.equal(ae[:,:1],abatch['network_input'])
        features['A']={'input':abatch['network_input'][index],'entry':ae[index]}
        if aname==name:features['A'].update(L1=skips[3][index],L2=skips[2][index],L3=cache['l3'][index])
        else:missing.append({'pair_id':pid,'variant':'A','missing_levels':['L1','L2','L3']})
        events=np.flatnonzero(target_track(metas['B'])['weak']);plots={'responses':{},'raw':{},'events':events.tolist(),'metadata':metas['C']}
        for variant in features:plots['raw'][variant]=features[variant]['input'][0].numpy()
        for level,stride in LEVELS.items():
            for contrast,x,y in [('BD','B','D'),('AD','A','D'),('CB','C','B')]:
                if level not in features[x] or level not in features[y]:continue
                row,energy,profile=response(features[x][level]-features[y][level],features[y][level],metas['B'],events,stride)
                row.update(pair_id=pid,level=level,contrast=contrast);all_response.append(row)
                plots['responses'][(level,contrast)]={'energy':energy.numpy(),'profile':profile.numpy(),'summary':row}
            for variant in ['A','B','C']:
                if level not in features[variant]:continue
                rows=path_scores(features[variant][level],metas[variant],events,metas,stride)
                for row in rows:row.update(pair_id=pid,variant=variant,level=level)
                all_paths+=rows
                lagrows=[]
                for lag in LAGS:
                    group=[r for r in rows if r['lag']==lag]
                    if not group:continue
                    lagrows.append({'lag':lag,'queries':len(group),'margin':float(np.mean([r['margin'] for r in group])),
                        'same':float(np.mean([r['scores']['same'] for r in group])),
                        'fixed':float(np.mean([r['scores']['fixed'] for r in group])),
                        'mirrored':float(np.mean([r['scores']['mirrored'] for r in group])),
                        'neighbor':float(np.mean([r['scores']['neighbor'] for r in group])) if 'neighbor' in group[0]['scores'] else None})
                summaries.append({'pair_id':pid,'variant':variant,'level':level,'lag_summary':lagrows,
                    'equal_lag_margin':float(np.mean([r['margin'] for r in lagrows])) if lagrows else None,
                    'positive_lags':sum(r['margin']>EPS for r in lagrows),'usable_lags':len(lagrows),'stable_advantage':stable(lagrows)})
        plot_data[pid]=plots
        print('scored cached layers',pid,flush=True)
    decisions=[]
    def find(pid,variant,level):return next((s for s in summaries if s['pair_id']==pid and s['variant']==variant and s['level']==level),None)
    for chosen in pairs:
        pid=chosen['pair_id']
        positive=[find(pid,'A',level) for level in LEVELS]
        positive_ok=all(s and s['stable_advantage'] for s in positive)
        bd={r['level']:r for r in all_response if r['pair_id']==pid and r['contrast']=='BD'}
        for variant in ['B','C']:
            upstream=all(find(pid,variant,l)['stable_advantage'] for l in ['input','entry','L1','L2'])
            down=find(pid,variant,'L3')['equal_lag_margin']<=EPS
            localization=(bd['L3']['core_fraction'] is not None and bd['L2']['core_fraction'] is not None and bd['L3']['core_fraction']<bd['L2']['core_fraction'])
            decisions.append({'pair_id':pid,'variant':variant,'normal_A_all_level_controls_pass':positive_ok,
                'upstream_input_entry_L1_L2_retained':upstream,'L3_margin_nonpositive':down,
                'BD_L3_core_concentration_lower_than_L2':localization,
                'partial_replay_triggered':positive_ok and upstream and down and localization})
    payload={'responses':all_response,'path_queries':all_paths,'path_summary':summaries,
        'missing':missing,'decisions':decisions,'new_encoder_forwards':0,'new_decoder_forwards':0,
        'learned_parameters_used':False,'input_adapter_preprocessing_only':True,'threshold_changed':False,
        'end_unix':time.time(),'interpretation':'operational fixed-descriptor evidence, not information-theoretic identifiability'}
    torch.save({'result':payload,'plots':plot_data},out/'analysis_cache.pt')
    report(out,payload,plot_data)


def report(out,result,plot_data):
    write(out/'result.json',result)
    for filename,rows in [('response_table.csv',result['responses']),('path_table.csv',[{k:v for k,v in s.items() if k!='lag_summary'} for s in result['path_summary']])]:
        with (out/filename).open('w') as stream:w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plot(out,plot_data,result['path_summary'])
    print(json.dumps({'path_summary':[{k:v for k,v in s.items() if k!='lag_summary'} for s in result['path_summary']],'decisions':result['decisions']}),flush=True)


def plot(out,plot_data,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for pid,data in plot_data.items():
        events=data['events'];lo=max(0,events[0]-12);hi=min(253,events[-1]+13);tr=target_track(data['metadata']);freq=np.asarray(tr['f_emit_hz'])
        left=max(0,int(freq[lo:hi].min())-8);right=min(255,int(freq[lo:hi].max())+9)
        fig,axes=plt.subplots(1,4,figsize=(15,4))
        limit=max(float(np.log1p(v[lo:hi,left:right]).max()) for v in data['raw'].values())
        for ax,variant in zip(axes,['A','B','C','D']):
            ax.imshow(np.log1p(data['raw'][variant][lo:hi,left:right]),origin='lower',aspect='auto',vmin=0,vmax=limit,extent=[left-.5,right-.5,lo-.5,hi-.5])
            ax.plot(freq[lo:hi],np.arange(lo,hi),color='cyan');ax.axhspan(events[0]-.5,events[-1]+.5,color='white',alpha=.15)
            ax.set(title=f'{variant}: log1p magnitude, shared scale',xlabel='Hz',ylabel='raw frame')
        fig.suptitle(pid+' : fixed paired observations');fig.tight_layout();fig.savefig(out/f'{pid.split(":")[-1]}_inputs.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(5,3,figsize=(15,16))
        for ri,level in enumerate(LEVELS):
            bd=data['responses'][(level,'BD')];image=bd['energy'][lo:hi,left:right];maximum=max(float(image.max()),1e-30)
            axes[ri,0].imshow(image/maximum,origin='lower',aspect='auto',vmin=0,vmax=1,extent=[left-.5,right-.5,lo-.5,hi-.5])
            axes[ri,0].plot(freq[lo:hi],np.arange(lo,hi),color='cyan',lw=.8)
            axes[ri,0].set(title=f'{level}: B-D energy / local max\ncore fraction={bd["summary"]["core_fraction"]:.4f}',xlabel='Hz',ylabel='raw frame')
            for contrast in ['BD','AD','CB']:
                response=data['responses'].get((level,contrast))
                if response is None:continue
                values=response['profile'];axes[ri,1].plot(np.arange(lo,hi),values[lo:hi]/max(float(values.max()),1e-30),label=contrast)
            axes[ri,1].axvspan(events[0]-.5,events[-1]+.5,color='gray',alpha=.2)
            axes[ri,1].set(title='Target-band time response / own global max',xlabel='raw frame');axes[ri,1].legend(fontsize=7)
            for variant in ['A','B','C']:
                s=next((s for s in summaries if s['pair_id']==pid and s['level']==level and s['variant']==variant),None)
                if s:axes[ri,2].plot([r['lag'] for r in s['lag_summary']],[r['margin'] for r in s['lag_summary']],marker='o',label=variant)
            axes[ri,2].axhline(0,color='black',lw=.6);axes[ri,2].set(title='Same cosine minus strongest fixed control',xlabel='raw lag',ylabel='margin');axes[ri,2].legend(fontsize=7)
        fig.suptitle(pid+' : all cached levels; normalized response shapes are not SNR');fig.tight_layout();fig.savefig(out/f'{pid.split(":")[-1]}_layers.png',dpi=140);plt.close(fig)


if __name__=='__main__':main()
