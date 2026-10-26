"""Opt-in identity/startup checks for the matched A2 readout experiment."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Callback, seed_everything

from src.experiments.run_artifacts import write_json_atomic


def state_digest(state):
    result = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        result.update(key.encode() + b'\0' + str((tuple(value.shape), value.dtype)).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def training_state_digest(value):
    """Stable digest of optimizer/scheduler/scaler trees, independent of device."""
    result = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            result.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            result.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            result.update(b'dict')
            for key in sorted(item, key=str):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            result.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            result.update(json.dumps(item, allow_nan=False).encode() + b'\0')

    visit(value)
    return result.hexdigest()


class ReadoutRunAudit(Callback):
    """No inference/target changes. Record initialization, data order and health."""

    def __init__(self, run_dir, initial_state_sha256, seed=42,
                 resume_checkpoint=None, legacy_rng_free=False):
        self.run_dir = Path(run_dir)
        self.initial_state_sha256 = initial_state_sha256
        self.seed = int(seed)
        self.startup_batches = []
        self.last_gradients_finite = False
        self.resume_checkpoint = resume_checkpoint
        self.legacy_rng_free = bool(legacy_rng_free)
        self.start_step = 0
        self.start_epoch = 0

    def on_fit_start(self, trainer, pl_module):
        assert trainer.world_size == 1, 'this protocol allocates one GPU per run'
        actual = state_digest(pl_module.model.state_dict())
        if self.resume_checkpoint:
            checkpoint = torch.load(self.resume_checkpoint, map_location='cpu')
            assert state_digest(pl_module.state_dict()) == state_digest(checkpoint['state_dict']), 'restored model differs'
            self.start_step = int(checkpoint['global_step'])
            self.start_epoch = int(checkpoint['epoch']) + 1
            self.resume_expected = {
                'optimizer': training_state_digest(checkpoint['optimizer_states']),
                'scheduler': training_state_digest(checkpoint['lr_schedulers']),
                'precision': training_state_digest(checkpoint.get(type(trainer.precision_plugin).__qualname__, {})),
            }
            self.resume_rng = checkpoint.get('readout_rng_state')
            assert self.resume_rng is not None or self.legacy_rng_free, 'legacy checkpoint lacks RNG; explicit verified RNG-free protocol required'
        else:
            assert actual == self.initial_state_sha256, 'initialization failed exact identity check'
        self.initial_head = pl_module.model.seg_head.weight.detach().clone()
        # Different candidate-head shapes consume different initialization RNG.
        # Reset only after model loading, before DataLoader iteration, in BOTH arms.
        seed_everything(self.seed, workers=True)
        OmegaConf.save(OmegaConf.create(dict(pl_module.hparams)), self.run_dir/'config_at_fit.yaml')
        self.fit_identity = {'initial_state_sha256':self.initial_state_sha256,
                             'loaded_state_sha256':actual, 'resume_checkpoint':self.resume_checkpoint,
                             'seed':self.seed,
                             'pid':os.getpid(), 'pgid':os.getpgid(0),
                             'global_rank':trainer.global_rank, 'world_size':trainer.world_size,
                             'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                             'parameters':sum(p.numel() for p in pl_module.model.parameters())}
        write_json_atomic(str(self.run_dir/'fit_identity.json'), self.fit_identity)
        status_path = self.run_dir/'status.json'
        if status_path.exists():
            status = json.loads(status_path.read_text())
            status.update(state='training', fit_identity=self.fit_identity)
            write_json_atomic(str(status_path),status)

    def on_train_start(self, trainer, pl_module):
        if not self.resume_checkpoint:
            return
        assert trainer.global_step == self.start_step, 'optimizer step did not resume'
        assert trainer.current_epoch == self.start_epoch, 'resume must start at next complete epoch'
        actual = {
            'optimizer': training_state_digest([o.state_dict() for o in trainer.optimizers]),
            'scheduler': training_state_digest([c.scheduler.state_dict() for c in trainer.lr_scheduler_configs]),
            'precision': training_state_digest(trainer.precision_plugin.state_dict()),
        }
        assert actual == self.resume_expected, 'optimizer/scheduler/scaler restore mismatch'
        if self.resume_rng is not None:
            random.setstate(self.resume_rng['python'])
            np.random.set_state(self.resume_rng['numpy'])
            torch.set_rng_state(self.resume_rng['torch'])
            if self.resume_rng['cuda']:
                torch.cuda.set_rng_state_all(self.resume_rng['cuda'])
        write_json_atomic(str(self.run_dir/'resume_verified.json'),
                          {**self.fit_identity, 'global_step':trainer.global_step,
                           'epoch':trainer.current_epoch, 'training_state_hashes':actual,
                           'legacy_rng_free':self.resume_rng is None,
                           'detect_anomaly':torch.is_anomaly_enabled()})

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint['readout_rng_state'] = {
            'python':random.getstate(), 'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def on_train_epoch_start(self, trainer, pl_module):
        self.order = hashlib.sha256()
        self.samples = 0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.batch_started = time.perf_counter()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if trainer.global_step >= self.start_step + 32:
            return
        gradients = [p.grad for p in pl_module.model.parameters() if p.requires_grad]
        assert all(g is not None for g in gradients), 'unused trainable parameter'
        self.last_gradients_finite = bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all())

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        rows = [(m['sample_id'],m['requested_snr_db'],m['scene_seed'],m['noise_seed']) for m in batch.metadata]
        assert all(m['epoch'] == trainer.current_epoch for m in batch.metadata), 'stale data epoch'
        self.order.update(json.dumps(rows).encode() + b'\n')
        self.samples += len(rows)
        if trainer.current_epoch != self.start_epoch or batch_idx >= 32:
            return
        loss = float((outputs['loss'] if isinstance(outputs, dict) else outputs).detach())
        assert math.isfinite(loss), 'non-finite training loss'
        self.startup_batches.append({'batch_idx':batch_idx,'loss':loss,'sample_ids':list(batch.keys),
                                     'wall_time':time.time(),
                                     'batch_seconds':time.perf_counter()-getattr(self,'batch_started',time.perf_counter())})
        if batch_idx == 0:
            self.input_sha256 = state_digest({'input':batch.network_input,'label':batch.ground_truth,
                                              'valid':batch.valid_mask})
        if batch_idx >= 7 and (batch_idx+1)%4 == 0:
            changed = not torch.equal(self.initial_head, pl_module.model.seg_head.weight.detach())
            payload = {**self.fit_identity, 'global_step':trainer.global_step,
                       'batches':self.startup_batches, 'first_batch_sha256':self.input_sha256,
                       'optimizer_update_observed':changed,'gradients_finite':self.last_gradients_finite,
                       'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                       'detect_anomaly':torch.is_anomaly_enabled(),
                       'normal':changed and self.last_gradients_finite}
            write_json_atomic(str(self.run_dir/'startup.json'), payload)

    def on_train_epoch_end(self, trainer, pl_module):
        directory = self.run_dir/'data_order'; directory.mkdir(exist_ok=True)
        write_json_atomic(str(directory/f'epoch{trainer.current_epoch:02d}.json'),
                          {'epoch':trainer.current_epoch,'samples':self.samples,'sha256':self.order.hexdigest()})
