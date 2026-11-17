#!/usr/bin/env python
"""Prepare, benchmark and run one A2 training with calibrated weak-line SNR."""
import hashlib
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
from pytorch_lightning import Callback
from src.callbacks.readout_run_audit import state_digest
from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.training_batch import SpecLineDataBatch
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from scripts.trajectory_paired_resume import install_vectorized_ota


class ArchiveCheckpoints(Callback):
    def __init__(self, destination):
        self.destination = Path(destination)

    def archive(self, trainer):
        source = Path(trainer.logger.log_dir)/'checkpoints/last.ckpt'
        ck = torch.load(source, map_location='cpu')
        epoch, step = int(ck['epoch']), int(ck['global_step'])
        assert step == (epoch + 1) * int(trainer.num_training_batches)
        assert ck['optimizer_states'] and ck['lr_schedulers'] and 'readout_rng_state' in ck
        del ck
        target = self.destination/f'epoch{epoch:02d}.ckpt'
        if target.exists():
            assert sha(source) == sha(target)
            return
        temporary = target.with_suffix('.ckpt.tmp')
        with source.open('rb') as src, temporary.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024); dst.flush(); os.fsync(dst.fileno())
        assert sha(source) == sha(temporary)
        os.link(temporary, target); temporary.unlink()
        print(f'archived epoch={epoch} step={step} sha256={sha(target)}', flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch and trainer.current_epoch % 3 == 0:
            self.archive(trainer)

    def on_fit_end(self, trainer, pl_module):
        self.archive(trainer)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare(scratch, durable):
    scratch.mkdir(exist_ok=False); durable.mkdir(exist_ok=False)
    for directory in ('tmp', 'mpl', 'run'):
        (scratch/directory).mkdir()
    (durable/'checkpoints').mkdir()
    base = ROOT/'runs/motion_correspondence_20261104/paired_supervision_20261105/control/resolved_config.yaml'
    original_root = Path(os.environ['CAL_ORIGINAL_ROOT'])
    initial = original_root/'runs/trajectory_feasibility_20261023/shared_score_20261030/initial_state.pt'
    expected = '745a1f5cfbcfc8b1fa472e8dd6e9be18e2d2312092d8b7fa10ba31896ab4bd45'
    assert state_digest(torch.load(initial, map_location='cpu')['state_dict']) == expected
    shutil.copy2(initial, scratch/'run/initial_state.pt')
    cfg = OmegaConf.load(base)
    assert cfg.trainer.max_epochs == 27 and cfg.data.dataset.len_each_epoch == 5400
    assert cfg.model.pglg.experiment_variant == 'A2' and not cfg.model.pglg.corr_supervision.offset_positive.enable
    for sim in (cfg.data.dataset.simulation, cfg.data.simulation.simulation):
        sim.weak_line_snr_1hz_db = [-3.0, 6.0]
        sim.fade.duration_frames = [32]
        sim.fade.attenuation_db = [6.0]
        sim.background.burst_db = 0.0
        sim.motion_evidence.background_type = 'white'
    cfg.checkpoint = str(scratch/'run/initial_state.pt')
    cfg.trainer.max_epochs = 54
    cfg.data.dataloader.num_workers = 8
    cfg.trainer.default_root_dir = str(scratch/'run')
    cfg.new_data_root = str(original_root/'runs/trajectory_feasibility_20261023/motion/data')
    cfg.experiment_name = 'motion_1hz_calibrated_C'
    cfg.callback.readout_audit.run_dir = str(scratch/'run')
    cfg.callback.readout_audit.reference_run = None
    cfg.callback.readout_audit.initial_state_sha256 = expected
    cfg.callback.archive = {'_target_': 'scripts.motion_calibrated_train.ArchiveCheckpoints',
                            'destination': str(durable/'checkpoints')}
    OmegaConf.save(cfg, scratch/'run/resolved_config.yaml')
    shutil.copy2(scratch/'run/resolved_config.yaml', durable/'resolved_config.yaml')
    snap = scratch/'source'; snap.mkdir()
    for name in ('src', 'scripts', 'config'):
        shutil.copytree(ROOT/name, snap/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT/'train.py', snap/'train.py')
    files = {str(p.relative_to(snap)): sha(p) for p in sorted(snap.rglob('*')) if p.is_file()}
    write(durable/'source_manifest.json', files)
    write(durable/'protocol.json', {'state':'prepared', 'DO_NOT_RELAUNCH':True,
          'model':'A2 C, no positive correspondence loss', 'initial_state_sha256':expected,
          'initial_file_sha256':sha(initial), 'config_sha256':sha(durable/'resolved_config.yaml'),
          'source_manifest_sha256':sha(durable/'source_manifest.json'), 'epochs':54,
          'samples_per_epoch':5400, 'batch_size':'selected after warmup', 'workers':8, 'seed':42,
          'weak_line_snr_1hz_db':'uniform [-3,6], ratio of weak-segment signal and noise powers',
          'fade':'32 s, 6 dB', 'background':'white, no burst', 'stress_minus6_in_training':False,
          'checkpoint_rule':'last epoch, archive every 3 epochs', 'evaluation':'pending'})


def verify(scratch, durable):
    p = json.loads((durable/'protocol.json').read_text())
    assert sha(durable/'resolved_config.yaml') == p['config_sha256']
    assert sha(scratch/'run/resolved_config.yaml') == p['config_sha256']
    assert sha(scratch/'run/initial_state.pt') == p['initial_file_sha256']
    assert sha(durable/'source_manifest.json') == p['source_manifest_sha256']
    files = json.loads((durable/'source_manifest.json').read_text())
    assert all(sha(scratch/'source'/name) == h for name, h in files.items())
    return OmegaConf.load(scratch/'run/resolved_config.yaml')


def benchmark(scratch, durable):
    cfg = verify(scratch, durable); torch.set_num_threads(2); install_vectorized_ota()
    ds = DatasetOnlineGenerate(instantiate(cfg.data.dataset), [], dataset_role='train')
    runs = []
    for batch_size in (4, 8, 12, 20):
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                            collate_fn=SpecLineDataBatch.default_collate_fn,
                            generator=torch.Generator().manual_seed(42))
        model = BiEGTrajLGNet.build(cfg.model, checkpoint=cfg.checkpoint).cuda().train()
        optim = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
        scaler = torch.cuda.amp.GradScaler(); torch.cuda.reset_peak_memory_stats()
        times = []; batches = iter(loader); torch.cuda.synchronize(); last = time.perf_counter()
        for i in range(18):
            batch = next(batches); received = time.perf_counter()
            assert all(-3 <= m['weak_line_snr_1hz_db'] <= 6 for m in batch.metadata)
            x = batch.network_input.cuda(non_blocking=True); y = batch.ground_truth.cuda(non_blocking=True)
            valid = batch.valid_mask.cuda(non_blocking=True); optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                _, loss = model.forward_train(x, y, valid_mask=valid, line_metadata=batch.metadata)
            assert torch.isfinite(loss); scaler.scale(loss).backward(); scaler.unscale_(optim)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            scaler.step(optim); scaler.update(); torch.cuda.synchronize(); end = time.perf_counter()
            times.append((received-last, end-last)); last = end
        measured = np.asarray(times[8:]); runs.append({'batch_size':batch_size,
            'samples_per_second':batch_size*10/float(measured[:,1].sum()),
            'mean_data_wait_s':float(measured[:,0].mean()), 'median_step_s':float(np.median(measured[:,1])),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        del batches, loader, model, optim, scaler, batch, x, y, valid, loss
        torch.cuda.empty_cache()
    selected = max(runs, key=lambda row: row['samples_per_second'])['batch_size']
    cfg.data.dataloader.batch_size = selected
    OmegaConf.save(cfg, scratch/'run/resolved_config.yaml')
    shutil.copy2(scratch/'run/resolved_config.yaml', durable/'resolved_config.yaml')
    protocol = json.loads((durable/'protocol.json').read_text())
    protocol.update(batch_size=selected, config_sha256=sha(durable/'resolved_config.yaml'),
                    steps_per_epoch=5400//selected, total_steps=54*(5400//selected))
    write(durable/'protocol.json', protocol)
    info = {'device':torch.cuda.get_device_name(), 'selected_batch_size':selected, 'runs':runs,
        'workers':8, 'warmup_steps':8, 'measured_steps':10,
        'finite_loss_gradients':True, 'precision':'fp16', 'scope':'isolated steps, no saved model updates'}
    write(durable/'benchmark.json', info); print(json.dumps(info), flush=True)


def train(scratch, durable):
    from src.train import train as run_training
    cfg = verify(scratch, durable)
    assert (durable/'benchmark.json').is_file() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    status = {'state':'starting', 'pid':os.getpid(), 'pgid':os.getpgrp(), 'start_unix':time.time(),
              'DO_NOT_RELAUNCH':True, 'gpu':0}
    with (durable/'launch.json').open('x') as f:
        json.dump(status, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    try:
        install_vectorized_ota(); run_training(cfg)
        last = scratch/'run/lightning_logs/version_0/checkpoints/last.ckpt'
        ck = torch.load(last, map_location='cpu')
        assert (ck['epoch'], ck['global_step']) == (53, 54*(5400//cfg.data.dataloader.batch_size))
        assert (durable/'checkpoints/epoch53.ckpt').is_file()
        status['state'] = 'training_complete_evaluation_pending'
    except BaseException as exc:
        status.update(state='failed', error=repr(exc)); raise
    finally:
        status['elapsed_seconds'] = time.time()-status['start_unix']
        write(durable/'status.json', status)


if __name__ == '__main__':
    torch.set_num_threads(2)
    {'prepare':prepare, 'benchmark':benchmark, 'train':train}[sys.argv[1]](
        Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
