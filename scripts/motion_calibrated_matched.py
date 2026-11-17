#!/usr/bin/env python
"""Prepare two calibrated-SNR comparisons against the existing C run."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from src.callbacks.readout_run_audit import state_digest
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.training_batch import SpecLineDataBatch
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from scripts.motion_calibrated_train import sha, write
from scripts.trajectory_paired_resume import install_vectorized_ota

ARMS = {'B': 2, 'supervised': 3}


def prepare(scratch, durable, reference):
    ref = json.loads((reference/'protocol.json').read_text())
    manifest = json.loads((reference/'source_manifest.json').read_text())
    assert sha(reference/'source_manifest.json') == ref['source_manifest_sha256']
    assert all((ROOT/name).is_file() and sha(ROOT/name) == digest for name, digest in manifest.items())
    assert (ref['epochs'], ref['samples_per_epoch'], ref['batch_size']) == (54, 5400, 20)
    assert sha(reference/'resolved_config.yaml') == ref['config_sha256']
    original = Path('/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/shared_score_20261030/initial_state.pt')
    original_state = torch.load(original, map_location='cpu')['state_dict']
    assert sha(original) == ref['initial_file_sha256'] and state_digest(original_state) == ref['initial_state_sha256']
    scratch.mkdir(exist_ok=False); durable.mkdir(exist_ok=False)
    snapshot = scratch/'source'; snapshot.mkdir()
    for name in ('src', 'scripts', 'config'):
        shutil.copytree(ROOT/name, snapshot/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT/'train.py', snapshot/'train.py')
    source = {str(p.relative_to(snapshot)):sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file()}
    write(durable/'source_manifest.json', source)
    for arm, gpu in ARMS.items():
        run = scratch/arm; out = durable/arm
        for p in (run, run/'tmp', run/'mpl', out, out/'checkpoints'): p.mkdir()
        cfg = OmegaConf.load(reference/'resolved_config.yaml')
        cfg.new_data_root = '/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/motion/data'
        cfg.trainer.default_root_dir = str(run); cfg.callback.readout_audit.run_dir = str(run)
        cfg.callback.readout_audit.reference_run = None
        cfg.callback.archive.destination = str(out/'checkpoints')
        cfg.experiment_name = f'motion_1hz_matched_{arm}'
        if arm == 'B':
            cfg.model.pglg.trajectory_correlation.frequency_offsets = [0]
        else:
            cfg.model.pglg.corr_supervision.offset_positive.enable = True
            cfg.model.pglg.corr_supervision.offset_positive.weight = .002
        torch.manual_seed(42)
        model = BiEGTrajLGNet(cfg.model); state = model.state_dict()
        different = [k for k in state if k not in original_state or state[k].shape != original_state[k].shape]
        expected = ['trajectory_correlation.structure_encoder.0.weight'] if arm == 'B' else []
        assert different == expected, different
        for name in state:
            state[name] = (original_state[name][:, [3, 10, 17, 24], :, :].clone()
                           if name in different else original_state[name].clone())
        model.load_state_dict(state, strict=True)
        init = run/'initial_state.pt'; torch.save({'state_dict':state, 'purpose':'matched initial state'}, init)
        cfg.checkpoint = str(init); cfg.callback.readout_audit.initial_state_sha256 = state_digest(state)
        OmegaConf.save(cfg, run/'resolved_config.yaml'); shutil.copy2(run/'resolved_config.yaml', out/'resolved_config.yaml')
        reloaded = BiEGTrajLGNet.build(cfg.model, checkpoint=str(init))
        assert state_digest(reloaded.state_dict()) == state_digest(state)
        write(out/'protocol.json', {'arm':arm, 'gpu':gpu, 'DO_NOT_RELAUNCH':True,
            'state':'prepared', 'source_manifest_sha256':sha(durable/'source_manifest.json'),
            'reference_source_manifest_sha256':ref['source_manifest_sha256'],
            'reference_config_sha256':ref['config_sha256'], 'config_sha256':sha(out/'resolved_config.yaml'),
            'initial_file_sha256':sha(init), 'initial_state_sha256':state_digest(state),
            'original_C_initial_state_sha256':ref['initial_state_sha256'],
            'different_initial_shapes':different, 'epochs':54, 'samples_per_epoch':5400,
            'batch_size':20, 'steps_per_epoch':270, 'total_steps':14580, 'workers':8,
            'weak_snr_1hz_db':'uniform [-3,6], weak-segment ratio of powers',
            'background':'white, no burst', 'fade':'32 seconds, 6 dB', 'seed':42,
            'comparison':'C runs on A40, this arm runs on A100; hardware-dependent numerics possible',
            'checkpoint_rule':'last epoch, archive every 3 epochs', 'evaluation':'pending'})


def verify(scratch, durable, arm):
    run = scratch/arm; out = durable/arm
    p = json.loads((out/'protocol.json').read_text())
    assert sha(out/'resolved_config.yaml') == sha(run/'resolved_config.yaml') == p['config_sha256']
    assert sha(run/'initial_state.pt') == p['initial_file_sha256']
    assert sha(durable/'source_manifest.json') == p['source_manifest_sha256']
    assert all(sha(scratch/'source'/n) == h for n,h in json.loads((durable/'source_manifest.json').read_text()).items())
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(p['gpu'])
    return OmegaConf.load(run/'resolved_config.yaml')


def benchmark(scratch, durable, arm):
    cfg = verify(scratch, durable, arm); torch.set_num_threads(2); install_vectorized_ota()
    ds = DatasetOnlineGenerate(instantiate(cfg.data.dataset), [], dataset_role='train')
    loader = DataLoader(ds, batch_size=20, shuffle=True, num_workers=8, pin_memory=True,
                        collate_fn=SpecLineDataBatch.default_collate_fn,
                        generator=torch.Generator().manual_seed(42))
    model = BiEGTrajLGNet.build(cfg.model, checkpoint=cfg.checkpoint).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(); torch.cuda.reset_peak_memory_stats()
    times = []; batches = iter(loader); torch.cuda.synchronize(); last = time.perf_counter()
    for i in range(18):
        batch = next(batches); received = time.perf_counter()
        assert all(-3 <= m['weak_line_snr_1hz_db'] <= 6 for m in batch.metadata)
        x = batch.network_input.cuda(non_blocking=True); y = batch.ground_truth.cuda(non_blocking=True)
        mask = batch.valid_mask.cuda(non_blocking=True); opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            _, loss = model.forward_train(x, y, valid_mask=mask, line_metadata=batch.metadata)
        assert torch.isfinite(loss); scaler.scale(loss).backward(); scaler.unscale_(opt)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        scaler.step(opt); scaler.update(); torch.cuda.synchronize(); end = time.perf_counter()
        times.append((received-last, end-last)); last = end
    measured = np.asarray(times[8:])
    result = {'device':torch.cuda.get_device_name(), 'batch_size':20, 'workers':8, 'warmup_steps':8,
              'measured_steps':10, 'samples_per_second':200/float(measured[:,1].sum()),
              'mean_data_wait_s':float(measured[:,0].mean()), 'median_step_s':float(np.median(measured[:,1])),
              'peak_allocated_bytes':torch.cuda.max_memory_allocated(), 'finite_loss_gradients':True,
              'scope':'isolated steps, no saved training updates'}
    write(durable/arm/'benchmark.json', result); print(json.dumps(result), flush=True)


def train(scratch, durable, arm):
    from src.train import train as run_training
    cfg = verify(scratch, durable, arm); out = durable/arm; run = scratch/arm
    assert (out/'benchmark.json').is_file()
    status = {'state':'starting', 'pid':os.getpid(), 'pgid':os.getpgrp(),
              'gpu':ARMS[arm], 'start_unix':time.time(), 'DO_NOT_RELAUNCH':True}
    with (out/'launch.json').open('x') as f:
        json.dump(status, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    try:
        install_vectorized_ota(); run_training(cfg)
        ck = torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt', map_location='cpu')
        assert (ck['epoch'], ck['global_step']) == (53, 14580)
        assert (out/'checkpoints/epoch53.ckpt').is_file()
        status['state'] = 'training_complete_evaluation_pending'
    except BaseException as exc:
        status.update(state='failed', error=repr(exc)); raise
    finally:
        status['elapsed_seconds'] = time.time()-status['start_unix']
        write(out/'status.json', status)


if __name__ == '__main__':
    torch.set_num_threads(2)
    mode = sys.argv[1]
    if mode == 'prepare':
        prepare(*(Path(x).resolve() for x in sys.argv[2:]))
    else:
        {'benchmark':benchmark, 'train':train}[mode](Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[4])
