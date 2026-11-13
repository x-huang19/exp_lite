#!/usr/bin/env python
"""Metadata-only fixed sample of the actual online training epoch populations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scripts.motion_evidence_data import digest
from src.callbacks.new_simulation_curriculum import NewSimulationCurriculumCallback
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.experiments.run_artifacts import write_json_atomic
from src.loss.offset_positive_loss import OffsetPositiveLoss
from src.loss.trajectory_correlation_loss import is_target_track


def main(config,out):
    assert not out.exists();out.mkdir(exist_ok=False)
    rng=np.random.default_rng(20261113);epochs=(0,13,26);n=100
    indices={str(e):sorted(map(int,rng.choice(5400,size=n,replace=False))) for e in epochs}
    write_json_atomic(str(out/'plan.json'),{'epochs':list(epochs),'sample_indices':indices,'sampling':'100 uniform dataset indices per epoch without replacement; fixed seed20261113',
      'config_sha256':digest(config),'new_model_forwards':0,'note':'index population is an actual training epoch; this is a metadata reconstruction sample, not recorded minibatch order',
      'DO_NOT_RELAUNCH':True})
    cfg=OmegaConf.load(config);dc=instantiate(cfg.data.dataset);assert dc.len_each_epoch==5400 and not dc.time_masking
    ds=DatasetOnlineGenerate(dc,[],dataset_role='train');obj=OffsetPositiveLoss([1,2,4,8],[-3,-2,-1,0,1,2,3]);torch.set_num_threads(1)
    counters={str(l):Counter() for l in (4,8,16,32)};variants=Counter();pairs=defaultdict(set)
    pair_sets={str(l):defaultdict(set) for l in (4,8,16,32)};stages={};start=time.monotonic()
    for epoch in epochs:
        ds.set_epoch(epoch)
        _,snr,mixed=NewSimulationCurriculumCallback._stage(cfg,epoch)
        dc.random_snr=bool(mixed);dc.snr=-int(snr);dc.snr_range=[-28,-19]
        stages[str(epoch)]={'mixed':bool(mixed),'snr':int(dc.snr),'snr_range':list(dc.snr_range)}
        for index in indices[str(epoch)]:
            sample=ds[index];m=sample.metadata;assert m['epoch']==epoch and m['dataset_index']==index
            variants[m['variant']]+=1;pairs[str(epoch)].add(m['pair_id']); tracks=m['line_tracks']
            full=obj.targets([m],(1,4,7,64,128));target=next((t for t in tracks if is_target_track(t,m)),None)
            if target is None:continue
            only=dict(m,line_tracks=[target]);alone=obj.targets([only],(1,4,7,64,128))
            neighbors=[x for x in tracks if x.get('role')=='background_neighbor']
            near=obj.targets([dict(m,line_tracks=[target]+neighbors)],(1,4,7,64,128)) if neighbors else alone
            freq=np.asarray(target['f_emit_hz']);weak=np.asarray(target['weak'],bool);off=np.asarray(target['true_off'],bool)
            for li,lag in enumerate((1,2,4,8)):
                c=counters[str(4*lag)];c['all_component_positive_query_lags']+=int(full[1][0,li].sum())
                for qt in range(64-lag):
                    q=qt*4;qf=int(np.floor(freq[q]/2+.5))
                    if not 0<=qf<128:continue
                    is_weak=bool(weak[q:q+4].any());is_off=bool(off[q:q+4].any())
                    if is_weak:
                        c['target_weak_intersecting_query_lags']+=1
                        pair_sets[str(4*lag)]['target_weak_intersecting'].add(m['pair_id'])
                        c['target_weak_full_block_query_lags']+=int(weak[q:q+4].all())
                        if alone[1][0,li,qt,qf]:
                            c['target_weak_alone_positive']+=1
                            if not near[1][0,li,qt,qf]:
                                c['target_weak_neighbor_conflict']+=1;pair_sets[str(4*lag)]['neighbor_conflict'].add(m['pair_id'])
                            elif not full[1][0,li,qt,qf]:
                                c['target_weak_other_conflict']+=1;pair_sets[str(4*lag)]['other_conflict'].add(m['pair_id'])
                            else:
                                c['target_weak_accepted']+=1
                                pair_sets[str(4*lag)]['target_weak_accepted'].add(m['pair_id'])
                                w=full[0][0,li,:,qt,qf]
                                c['target_weak_nonzero_offset_mass']+=int(w[:3].sum()+w[4:].sum()>1e-7)
                                c['target_weak_zero_absent_at_source_anchor']+=int(w[3]<1e-7)
                                source=freq[(qt+lag)*4:(qt+lag+1)*4]
                                zero_absent=bool(np.all(np.abs((source-2*qf)/2)>=1.))
                                c['target_weak_zero_absent_entire_source_block']+=int(zero_absent)
                                if zero_absent:pair_sets[str(4*lag)]['zero_absent_entire_source_block'].add(m['pair_id'])
                    if is_off:
                        c['target_off_intersecting_query_lags']+=1
                        assert not alone[1][0,li,qt,qf],(epoch,index,lag,q)
                        c['target_off_positive']+=int(alone[1][0,li,qt,qf])
    result={'sampled_indices':n*len(epochs),'sampled_by_epoch':n,'epochs':list(epochs),'variants':dict(variants),
      'unique_pairs_by_epoch':{e:len(v) for e,v in pairs.items()},'curriculum':stages,
      'by_lag':{k:dict(v) for k,v in counters.items()},
      'distinct_sampled_pairs_by_lag':{k:{name:len(ids) for name,ids in groups.items()} for k,groups in pair_sets.items()},
      'seconds':time.monotonic()-start,'limitations':'reconstructed deterministic dataset-index sample, not full training log or count of independent trajectories; target+neighbor attribution isolates that conflict only; curriculum SNR does not change geometry'}
    write_json_atomic(str(out/'complete.json'),result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
