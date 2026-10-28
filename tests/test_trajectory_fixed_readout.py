import copy
import json
from types import SimpleNamespace

import torch

from scripts.trajectory_readout_train import copy_shared_initialization
from src.callbacks.readout_run_audit import ReadoutRunAudit, state_digest
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.module.blocks.trajectory_correlation import TrajectoryCorrelation, _shift_tensor
from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer
from tests.test_bi_eg_traj_lg_forward import _tiny_config


def test_fixed_read_uses_same_frequency_and_masks_time_edge():
    torch.manual_seed(7)
    feature = torch.randn(1,4,6,5)
    corr = TrajectoryCorrelation(4,4,temporal_lags=[1,2],frequency_offsets=[0],structure_channels=28)
    result = corr(feature)
    q = torch.nn.functional.normalize(corr.q_proj(feature),dim=1)
    k = torch.nn.functional.normalize(corr.k_proj(feature),dim=1)
    expected = torch.stack([(q*_shift_tensor(k,lag,0)).sum(1)/corr.temperature for lag in (1,2)],1)
    torch.testing.assert_close(result['trajectory_correlation'][:,:,0],expected)
    assert corr.offset_logits_head is None
    assert corr.structure_encoder[0].out_channels == 28
    mixer = TrajectoryAlignedMixer(4,temporal_lags=[1,2],frequency_offsets=[0],align_channels=4)
    lag_weights = torch.full((1,2,6,5),.5)
    actual, entropy = mixer._soft_align(feature,result['offset_logits'],result['correlation_valid_mask'],lag_weights)
    wanted = sum(.5*_shift_tensor(feature,lag,0)*result['correlation_valid_mask'][:,i] for i,lag in enumerate((1,2)))
    torch.testing.assert_close(actual,wanted)
    assert torch.count_nonzero(actual[:,:,-1]) == 0
    assert torch.count_nonzero(entropy) == 0


def test_half_logits_keep_partial_and_all_invalid_alignment_finite():
    mixer = TrajectoryAlignedMixer(4, temporal_lags=[1, 2], frequency_offsets=[0], align_channels=4)
    feature = torch.ones(1, 4, 6, 5)
    logits = torch.zeros(1, 2, 1, 6, 5, dtype=torch.float16, requires_grad=True)
    valid = torch.ones_like(logits, dtype=torch.bool)
    valid[:, 1, :, -2:] = False
    valid[:, 0, :, -1:] = False
    lag_weights = torch.full((1, 2, 6, 5), .5)
    aligned, _ = mixer._soft_align(feature, logits, valid, lag_weights)
    assert torch.isfinite(aligned).all()
    torch.testing.assert_close(aligned[:, :, :-2], torch.ones_like(aligned[:, :, :-2]))
    torch.testing.assert_close(aligned[:, :, -2], torch.full_like(aligned[:, :, -2], .5))
    assert torch.count_nonzero(aligned[:, :, -1]) == 0
    aligned.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_matched_initialization_fusion_and_all_fixed_parameters_train():
    previous = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        config = _tiny_config()
        config.pglg['experiment_variant'] = 'A2'
        config.pglg['trajectory_correlation']['structure_channels'] = 28
        along = BiEGTrajLGNet(config)
        fixed_cfg = copy.deepcopy(config)
        fixed_cfg.pglg['trajectory_correlation']['frequency_offsets'] = [0]
        fixed = BiEGTrajLGNet(fixed_cfg)
        before = state_digest(along.state_dict())
        report = copy_shared_initialization(along,fixed)
        assert report['shared_tensors'] > 0 and state_digest(along.state_dict()) == before
        captured = []
        handle = fixed.trajectory_mixer.align_proj.register_forward_pre_hook(lambda m,a:captured.append(a[0].shape))
        x = torch.randn(2,1,16,32)
        _, loss = fixed.forward_train(x,torch.randint(0,2,x.shape).float())
        handle.remove()
        loss.backward()
        assert captured == [torch.Size([2,32,4,16])]
        assert torch.isfinite(loss)
        for name, parameter in fixed.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
        for module in (fixed.trajectory_correlation.q_proj,fixed.trajectory_correlation.k_proj,
                       fixed.trajectory_mixer.value_proj,fixed.trajectory_mixer.align_proj[0]):
            assert torch.count_nonzero(module.weight.grad) > 0
    finally:
        torch.set_num_threads(previous)


def test_startup_audit_verifies_loaded_state_rng_data_and_update(tmp_path):
    model = SimpleNamespace(seg_head=torch.nn.Conv2d(1,1,1))
    model.state_dict = model.seg_head.state_dict
    model.parameters = model.seg_head.parameters
    module = SimpleNamespace(model=model,hparams={})
    trainer = SimpleNamespace(world_size=1,global_rank=0,current_epoch=0,global_step=0)
    audit = ReadoutRunAudit(tmp_path,state_digest(model.state_dict()))
    audit.on_fit_start(trainer,module)
    actual = torch.rand(3)
    torch.manual_seed(42)
    assert torch.equal(actual,torch.rand(3))
    audit.on_train_epoch_start(trainer,module)
    batch = SimpleNamespace(metadata=[{'sample_id':'train:p0:B','requested_snr_db':-20,
                                       'scene_seed':123,'noise_seed':626,'epoch':0}],
                            keys=['train:p0:B'],network_input=torch.ones(1,1,2,2),
                            ground_truth=torch.ones(1,1,2,2),valid_mask=torch.ones(1,1,2,2))
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    audit.on_before_optimizer_step(trainer,module,None)
    with torch.no_grad():
        model.seg_head.weight.add_(.001)
    for i in range(8):
        trainer.global_step = i+1
        audit.on_train_batch_end(trainer,module,{'loss':torch.tensor(.1)},batch,i)
    audit.on_train_epoch_end(trainer,module)
    startup = json.loads((tmp_path/'startup.json').read_text())
    assert startup['normal'] and startup['global_step'] == 8
    assert len(startup['batches']) == 8
    assert json.loads((tmp_path/'data_order/epoch00.json').read_text())['samples'] == 8
