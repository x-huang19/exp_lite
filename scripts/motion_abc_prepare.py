#!/usr/bin/env python
"""Prepare matched A/B initial states and configs against completed C control."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omegaconf import OmegaConf
from src.callbacks.readout_run_audit import state_digest
from src.model.BiEGTrajLGNet import BiEGTrajLGNet


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main(study, scratch, initial):
    pair = study/'paired_supervision_20261105'
    base = pair/'control/resolved_config.yaml'
    reference = pair/'recovery_20261105/recovery_epoch10_20261105/supervised_resume11_20261112/supervised/data_order'
    cfg = OmegaConf.load(base)
    assert cfg.model.pglg.experiment_variant == 'A2' and cfg.trainer.max_epochs == 27
    assert cfg.data.dataset.len_each_epoch == 5400 and cfg.data.dataloader.batch_size == 4
    assert not cfg.model.pglg.corr_supervision.offset_positive.enable
    assert cfg.model.pglg.trajectory_correlation.candidate_score == 'shared_correlation'
    assert list(cfg.model.pglg.trajectory_correlation.frequency_offsets) == list(range(-3, 4))
    assert len(list(reference.glob('epoch*.json'))) == 27
    original = torch.load(initial, map_location='cpu')['state_dict']
    expected = '745a1f5cfbcfc8b1fa472e8dd6e9be18e2d2312092d8b7fa10ba31896ab4bd45'
    assert state_digest(original) == expected
    scratch.mkdir(exist_ok=False)
    ref_dest = scratch/'reference_order/data_order'
    ref_dest.mkdir(parents=True)
    for path in sorted(reference.glob('epoch*.json')):
        shutil.copy2(path, ref_dest/path.name)
        assert sha(path) == sha(ref_dest/path.name)
    result = {}
    for arm in ('A', 'B'):
        run = scratch/arm
        run.mkdir()
        config = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        if arm == 'A':
            config.model.pglg.experiment_variant = 'A0'
        else:
            config.model.pglg.trajectory_correlation.frequency_offsets = [0]
        torch.manual_seed(42)
        model = BiEGTrajLGNet(config.model)
        state = model.state_dict()
        different = [k for k in state if k not in original or state[k].shape != original[k].shape]
        if arm == 'A':
            assert not different
        else:
            assert different == ['trajectory_correlation.structure_encoder.0.weight'], different
        for name in state:
            if name not in different:
                state[name] = original[name].clone()
        if arm == 'B':
            name = different[0]
            # C's layout is lag-major, offset -3..3: retain zero for each lag.
            state[name] = original[name][:, [3, 10, 17, 24], :, :].clone()
            assert state[name].shape == model.state_dict()[name].shape
        model.load_state_dict(state, strict=True)
        common = sorted(set(state) - set(different))
        assert all(torch.equal(state[k], original[k]) for k in common)
        init = run/'initial_state.pt'
        torch.save({'state_dict': state, 'purpose': 'matched initialization, not a trained checkpoint'}, init)
        config.checkpoint = str(init)
        config.resume = False
        if 'resume_checkpoint' in config:
            config.resume_checkpoint = None
        config.trainer.default_root_dir = str(run)
        config.callback.readout_audit.run_dir = str(run)
        config.callback.readout_audit.reference_run = str(scratch/'reference_order')
        config.callback.readout_audit.initial_state_sha256 = state_digest(state)
        config.experiment_name = 'motion_abc_' + arm
        OmegaConf.save(config, run/'resolved_config.yaml')
        reloaded = BiEGTrajLGNet.build(config.model, checkpoint=str(init))
        assert state_digest(reloaded.state_dict()) == state_digest(state)
        result[arm] = {'parameters': sum(p.numel() for p in model.parameters()),
                       'initial_state_sha256': state_digest(state), 'initial_file_sha256': sha(init),
                       'config_sha256': sha(run/'resolved_config.yaml'),
                       'shared_tensor_count': len(common), 'different_shapes': different}
    out = scratch/'prepared.json'
    out.write_text(json.dumps({'state': 'prepared_not_launched', 'reference_initial_state_sha256': expected,
                               'reference_config_sha256': sha(base), 'arms': result,
                               'initialization': 'shared tensors copied exactly; B first correlation convolution retains zero-offset channel for each lag',
                               'DO_NOT_RELAUNCH': True}, indent=2, sort_keys=True)+'\n')
    print(out.read_text())


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(*(Path(p).resolve() for p in sys.argv[1:]))
