from types import SimpleNamespace

import pytest
import torch

from scripts.motion_abc_run import ArchiveCheckpoints


def test_archive_checks_progress_and_preserves_published_checkpoint(tmp_path):
    log = tmp_path/'log'
    (log/'checkpoints').mkdir(parents=True)
    destination = tmp_path/'durable'
    destination.mkdir()
    checkpoint = log/'checkpoints/last.ckpt'
    data = {'epoch': 2, 'global_step': 4050, 'optimizer_states': [{}],
            'lr_schedulers': [{}], 'readout_rng_state': {}}
    torch.save(data, checkpoint)
    archive = ArchiveCheckpoints(destination)
    trainer = SimpleNamespace(logger=SimpleNamespace(log_dir=str(log)))
    archive.archive(trainer)
    published = destination/'epoch02.ckpt'
    assert published.read_bytes() == checkpoint.read_bytes()
    archive.archive(trainer)
    data['global_step'] = 1
    torch.save(data, checkpoint)
    with pytest.raises(AssertionError):
        archive.archive(trainer)
    assert torch.load(published)['global_step'] == 4050
