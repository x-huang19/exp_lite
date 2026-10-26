#!/usr/bin/env python
"""Continue only missing authorized v4 work after the original coordinator exits.

Never relaunch the old cohort. Reuse finished training, recover evaluation-only
failures, and refuse any failed/incomplete training instead of restarting it.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments.run_artifacts import build_provenance,write_json_atomic
from scripts.v4_mainline_run import write_report


def now():return datetime.now(timezone.utc).isoformat()


def gpu_wait(gpu,status_path):
    while True:
        result=subprocess.run(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        pids=[p.strip() for p in result.stdout.splitlines() if p.strip()]
        if not pids:return
        write_json_atomic(str(status_path),{'state':'waiting_resource','checked_at':now(),'gpu':gpu,
                                           'occupied_pids':pids,'action':'wait; never terminate or preempt'})
        time.sleep(120)


def run_one(args,rung,seed,gpu):
    name=f'V4_MAINLINE_{rung}_seed{seed}'
    run=args.output/name
    status_path=run/'status.json'
    if status_path.exists():
        saved=json.loads(status_path.read_text())
        if saved.get('state')=='complete' and (run/'eval/last/metrics.json').exists():return run
        raise RuntimeError(f'{name} has continuation status {saved.get("state")}; inspect instead of duplicate/restart')
    original=args.original/name
    old_path=original/'status.json'
    previous=json.loads(old_path.read_text()) if old_path.exists() else None
    if previous is None and original.exists() and any(original.glob('**/*.ckpt')):
        raise RuntimeError(f'{name}: original checkpoints exist without status; inspect rather than restart')
    if previous and previous.get('training_exit_code') != 0:
        raise RuntimeError(f'{name}: original training not verified successful; see {old_path}. No automatic retraining.')
    run.mkdir(parents=True,exist_ok=True)
    status={'run':name,'rung':rung,'seed':seed,'gpu':gpu,'state':'queued','start_time':time.time(),
            'evaluation_source':build_provenance(str(ROOT)),'original_status':str(old_path) if previous else None,
            'DO_NOT_RELAUNCH':'YES'}
    write_json_atomic(str(status_path),status)
    gpu_wait(gpu,args.output/f'gpu{gpu}_resource.json')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
    if previous:
        status.update(training_source_root=str(args.original_source),training_seconds=previous.get('training_seconds'),
                      training_exit_code=0,training_reused=True)
        source_run=original
    else:
        # Remaining original rows retain the original frozen training code;
        # CAU alone uses this new paper-reproduction implementation.
        source=ROOT if rung=='CAU' else args.original_source
        command=[sys.executable,str(source/'scripts/trajlg_formal_launch.py'),
                 '--rung',rung,'--model-seed',str(seed),'--protocol','V4_MAINLINE',
                 '--config-name','train_v4_cau' if rung=='CAU' else 'train_v4_mainline',
                 '--run-root',str(args.output),'--manifest',str(args.output/'data/manifest.json'),
                 '--num-workers',str(args.workers),'--gpu',str(gpu),'--execute']
        status.update(state='training',training_command=command,training_source_root=str(source),
                      training_source=build_provenance(str(source)),training_reused=False)
        write_json_atomic(str(status_path),status);write_report(args.original,args.output)
        begin=time.monotonic()
        with (run/'continuation_train.log').open('w') as log:
            result=subprocess.run(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
        status.update(training_exit_code=result.returncode,training_seconds=time.monotonic()-begin)
        if result.returncode:
            status['state']='failed_training';write_json_atomic(str(status_path),status)
            raise RuntimeError(f'{name} training failed; no automatic restart')
        source_run=run
    configs=sorted(source_run.glob('**/config_final.yaml'))
    if not configs:raise FileNotFoundError(f'{name}: no terminal config_final.yaml')
    config=configs[-1];checkpoint=config.parent/'checkpoints/last.ckpt'
    import torch
    saved=torch.load(checkpoint,map_location='cpu')
    if saved.get('epoch') != 26 or saved.get('global_step') != 36450:
        raise RuntimeError(f'{name}: checkpoint has not completed fixed 27x1350 budget')
    status.update(state='evaluating',checkpoint=str(checkpoint),config=str(config),
                  checkpoint_epoch=saved['epoch'],global_step=saved['global_step'])
    del saved
    write_json_atomic(str(status_path),status)
    command=[sys.executable,str(ROOT/'scripts/v4_mainline_evaluate.py'),'--run-dir',str(source_run),
             '--config',str(config),'--checkpoint',str(checkpoint),'--output-dir',str(run/'eval/last')]
    with (run/'continuation_eval.log').open('w') as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    status['evaluation_exit_code']=result.returncode
    if result.returncode:
        status['state']='failed_evaluation';write_json_atomic(str(status_path),status)
        raise RuntimeError(f'{name}: evaluation failed; preserve training')
    if rung in ('A2','A2-S','CAU'):
        command += ['--external-manifest',str(args.real_root/'semi_synthetic/manifest.json'),
                    '--threshold-file',str(run/'eval/last/threshold.json'),'--skip-cost']
        output_index=command.index('--output-dir')+1
        command[output_index]=str(run/'eval/semi_synthetic')
        with (run/'external_eval.log').open('w') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        status['semi_synthetic_exit_code']=result.returncode
        if result.returncode:
            status['state']='failed_external';write_json_atomic(str(status_path),status)
            raise RuntimeError(f'{name}: external evaluation failed; preserve checkpoint and simulation results')
        if seed==42:
            subprocess.run([sys.executable,str(ROOT/'scripts/v4_real_inference.py'),
                '--manifest',str(args.real_root/'manifest.json'),'--reference',str(args.real_root/'independent_reference.json'),
                '--checkpoint',str(checkpoint),'--config',str(config),
                '--output',str(args.real_root/f'qualitative-{rung}-seed42-final')],cwd=ROOT,env=env,check=True)
    status.update(state='complete',total_seconds=time.time()-status['start_time'],completed_at=now())
    write_json_atomic(str(status_path),status);write_report(args.original,args.output)
    return run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--original-source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--real-root',type=Path,help='versioned real20 inputs and independent references')
    parser.add_argument('--after-pid',type=int,required=True)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    for key in ('original','original_source','output'):setattr(args,key,getattr(args,key).resolve())
    args.real_root=(args.real_root or args.output/'real20').resolve()
    queue=args.output/'continuation_status.json'
    # Exclusive ownership: another chat cannot start a second continuation.
    with (args.output/'continuation.lock').open('x') as handle:handle.write(str(os.getpid()))
    status={'state':'waiting_original_coordinator','pid':os.getpid(),'after_pid':args.after_pid,
            'command':sys.argv,'created_at':now(),'source':build_provenance(str(ROOT)),
            'scope':'existing planned rows only, plus CAU 42/6/7777 and frozen external evaluation',
            'DO_NOT_RELAUNCH':'YES'}
    write_json_atomic(str(queue),status)
    try:
        subprocess.run(['tail',f'--pid={args.after_pid}','--sleep-interval=60','-f','/dev/null'],check=True)
        # Original subprocesses may survive an exceptional coordinator exit.
        for gpu in (4,5):gpu_wait(gpu,args.output/f'gpu{gpu}_resource.json')
        status.update(state='continuing_missing_work',updated_at=now());write_json_atomic(str(queue),status)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for seed in (42,6,7777):
                list(pool.map(lambda job:run_one(args,*job),[('A2',seed,4),('A2-S',seed,5)]))
                run_one(args,'CAU',seed,4)
                if seed==42:run_one(args,'A2-S-no-corr',42,4)
        status.update(state='complete',completed_at=now());write_json_atomic(str(queue),status)
        write_report(args.original,args.output)
    except Exception as error:
        status.update(state='blocked',error=str(error),updated_at=now())
        write_json_atomic(str(queue),status);write_report(args.original,args.output)
        raise


if __name__=='__main__':main()
