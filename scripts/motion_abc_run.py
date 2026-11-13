#!/usr/bin/env python
"""Run one prepared A/B arm with checked periodic durable checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Callback
from scripts.trajectory_paired_resume import install_vectorized_ota


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class ArchiveCheckpoints(Callback):
    """Copy a completed checkpoint every three epochs and at fit completion."""
    def __init__(self, destination):
        self.destination = Path(destination)

    def archive(self, trainer):
        source = Path(trainer.logger.log_dir)/'checkpoints/last.ckpt'
        if not source.exists():
            raise FileNotFoundError(source)
        ck = torch.load(source, map_location='cpu')
        epoch, step = int(ck['epoch']), int(ck['global_step'])
        assert step == (epoch + 1) * 1350
        assert ck['optimizer_states'] and ck['lr_schedulers'] and 'readout_rng_state' in ck
        del ck
        target = self.destination / f'epoch{epoch:02d}.ckpt'
        if target.exists():
            assert sha(source) == sha(target)
            return
        temporary = target.with_suffix('.ckpt.tmp')
        with source.open('rb') as src, temporary.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush(); os.fsync(dst.fileno())
        assert sha(source) == sha(temporary)
        os.link(temporary, target)
        temporary.unlink()
        print(f'archived epoch={epoch} step={step} sha256={sha(target)}', flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch and trainer.current_epoch % 3 == 0:
            self.archive(trainer)

    def on_fit_end(self, trainer, pl_module):
        self.archive(trainer)


def main(run, destination):
    from src.train import train
    if os.environ.get('CUDA_VISIBLE_DEVICES') is None:
        raise RuntimeError('one explicitly selected GPU is required')
    cfg = OmegaConf.load(run/'resolved_config.yaml')
    prepared = json.loads((run.parent/'prepared.json').read_text())['arms'][run.name]
    assert sha(run/'resolved_config.yaml') == prepared['config_sha256']
    assert sha(run/'initial_state.pt') == prepared['initial_file_sha256']
    assert destination.is_dir()
    cfg.callback.archive = {'_target_': 'scripts.motion_abc_run.ArchiveCheckpoints', 'destination': str(destination)}
    install_vectorized_ota()
    train(cfg)
    ck = torch.load(run/'lightning_logs/version_0/checkpoints/last.ckpt', map_location='cpu')
    assert (ck['epoch'], ck['global_step']) == (26, 36450)
    assert (destination/'epoch26.ckpt').is_file()
    assert len(list((run/'data_order').glob('epoch*.json'))) == 27
    print('training_complete', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
