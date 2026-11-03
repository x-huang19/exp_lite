#!/usr/bin/env python
"""Run existing pair-weighted cache readers for the three planned contrasts."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from scripts import trajectory_position_results as position
from scripts import trajectory_dual_candidate_results as independent
from scripts import trajectory_paired_peak_errors as peaks
from scripts import trajectory_temporal_cache as temporal
from src.experiments.run_artifacts import write_json_atomic


def main(pair):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU only')
    start=time.monotonic();fixed=pair/'fixed';shared=pair/'shared';contrast=pair/'shared_vs_fixed'
    assert all((p/'evaluation/complete.json').is_file() for p in (fixed,shared))
    done=pair/'paired_analysis_complete.json'
    if done.exists():raise FileExistsError(done)
    contrast.mkdir(exist_ok=True)
    protocol=contrast/'protocol.json';link=contrast/'evaluation'
    if not protocol.exists():
        data=json.loads((shared/'protocol.json').read_text());data['baseline_evaluation']=str(fixed/'evaluation')
        write_json_atomic(str(protocol),data)
    if not link.exists():link.symlink_to(shared/'evaluation',target_is_directory=True)
    for run in (fixed,shared,contrast):
        if not (run/'results/complete.json').exists():position.main(run)
    outputs={}
    for arm,run in [('fixed',fixed),('shared',shared)]:
        out=run/'temporal_diagnostics';temporal.analyze(run/'evaluation',out);temporal.plot_summary(out);outputs[arm]=out
    old={arm:Path(json.loads((run/'protocol.json').read_text())['baseline_evaluation']).parent/'temporal_diagnostics_20261028'
         for arm,run in [('fixed',fixed),('shared',shared)]}
    for a,b,dest in ((old['fixed'],outputs['fixed'],fixed/'temporal_before_after.json'),
                     (old['shared'],outputs['shared'],shared/'temporal_before_after.json'),
                     (outputs['fixed'],outputs['shared'],contrast/'temporal_paired.json')):
        if not dest.exists():temporal.compare(a,b,dest)
    for run in (fixed,shared,contrast):
        if not (run/'results/independent_results_all_truths.json').exists():independent.main(run)
        if not (run/'results/paired_peak_errors.json').exists():peaks.main(run)
    write_json_atomic(str(done),{'state':'complete','seconds':time.monotonic()-start,
      'comparisons':['fixed_before_after','shared_before_after','shared_vs_fixed'],
      'new_forwards':0,'pair_weighted':True})


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]).resolve())
