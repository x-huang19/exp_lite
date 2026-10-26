"""Real Lightning boundary test: continuation must preserve optimizer and epoch order."""
import json

import pytest
import torch
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from src.callbacks.readout_run_audit import ReadoutRunAudit, state_digest, training_state_digest
from src.data.training_batch import SpecLineDataSample, SpecLineDataBatch


class _Samples(Dataset):
    epoch = 0

    def __len__(self):
        return 32

    def __getitem__(self, i):
        x = torch.full((1, 2, 2), (i + 1) / 32)
        return SpecLineDataSample(
            key=f'e{self.epoch}:i{i}', network_input=x, ground_truth=x * .3,
            metadata={'sample_id':f'e{self.epoch}:i{i}', 'requested_snr_db':-20,
                      'scene_seed':i + self.epoch * 32, 'noise_seed':i + 512,
                      'epoch':self.epoch},
        )


class _Task(LightningModule):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.seg_head = torch.nn.Conv2d(1, 1, 1)
        self.samples = _Samples()
        self.order = []

    def training_step(self, batch, batch_idx):
        self.order.extend(batch.keys)
        return torch.nn.functional.mse_loss(self.model.seg_head(batch.network_input), batch.ground_truth)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=.01)
        return [optimizer], [torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=.8)]

    def train_dataloader(self):
        return DataLoader(self.samples, batch_size=4, num_workers=0,
                          sampler=DistributedSampler(self.samples, num_replicas=1, rank=0, seed=42),
                          collate_fn=SpecLineDataBatch.default_collate_fn)

    def on_train_epoch_start(self):
        self.samples.epoch = self.current_epoch


def _fit(root, epochs, checkpoint=None, legacy=False):
    seed_everything(42, workers=True)
    root.mkdir()
    task = _Task()
    audit = ReadoutRunAudit(root, state_digest(task.model.state_dict()),
                           resume_checkpoint=str(checkpoint) if checkpoint else None,
                           legacy_rng_free=legacy)
    save = ModelCheckpoint(dirpath=root/'checkpoints', save_last=True, save_top_k=0)
    trainer = Trainer(accelerator='cpu', devices=1, max_epochs=epochs,
                      logger=False, enable_progress_bar=False, enable_model_summary=False,
                      callbacks=[audit, save], num_sanity_val_steps=0, detect_anomaly=False)
    trainer.fit(task, ckpt_path=str(checkpoint) if checkpoint else None)
    return trainer, task, root/'checkpoints/last.ckpt'


def test_full_epoch_resume_matches_uninterrupted_training_and_data(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        full, reference, _ = _fit(tmp_path/'full', 3)
        _, _, first = _fit(tmp_path/'first', 1)
        # Match the actual historical checkpoint: it predates RNG persistence.
        legacy = torch.load(first, map_location='cpu')
        legacy.pop('readout_rng_state')
        legacy_path = tmp_path/'legacy.ckpt'
        torch.save(legacy, legacy_path)
        resumed, result, final = _fit(tmp_path/'resumed', 3, legacy_path, legacy=True)
        assert resumed.global_step == full.global_step == 24
        assert resumed.current_epoch == full.current_epoch == 3
        assert state_digest(result.state_dict()) == state_digest(reference.state_dict())
        assert training_state_digest(resumed.optimizers[0].state_dict()) == training_state_digest(full.optimizers[0].state_dict())
        assert resumed.lr_scheduler_configs[0].scheduler.state_dict() == full.lr_scheduler_configs[0].scheduler.state_dict()
        assert result.order == reference.order[32:]
        proof = json.loads((tmp_path/'resumed/resume_verified.json').read_text())
        assert proof['global_step'] == 8 and proof['epoch'] == 1
        assert proof['legacy_rng_free'] and not proof['detect_anomaly']
        startup = json.loads((tmp_path/'resumed/startup.json').read_text())
        assert startup['normal'] and startup['global_step'] == 16
        assert 'readout_rng_state' in torch.load(final, map_location='cpu')
        # Subsequent recovery uses the newly persisted RNG, without legacy opt-in.
        _, with_rng, _ = _fit(tmp_path/'with_rng', 3, first)
        assert state_digest(with_rng.state_dict()) == state_digest(reference.state_dict())
        assert with_rng.order == reference.order[32:]
    finally:
        torch.set_num_threads(previous)


def test_legacy_resume_requires_explicit_verified_protocol(tmp_path):
    _, _, first = _fit(tmp_path/'first', 1)
    legacy = torch.load(first, map_location='cpu')
    legacy.pop('readout_rng_state')
    legacy_path = tmp_path/'legacy.ckpt'
    torch.save(legacy, legacy_path)
    with pytest.raises(AssertionError, match='legacy checkpoint lacks RNG'):
        _fit(tmp_path/'unverified', 2, legacy_path)
