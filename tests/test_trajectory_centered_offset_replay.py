import torch
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from tests.test_bi_eg_traj_lg_forward import _tiny_config
from scripts.trajectory_mechanism_check import replay
from scripts.trajectory_coordinate_probe import state_digest
from scripts.trajectory_centered_offset_replay import cached_replay


def test_cached_offset_candidate_has_no_encoder_call_and_preserves_state():
    torch.manual_seed(31)
    cfg=_tiny_config();cfg.pglg['experiment_variant']='A2'
    model=BiEGTrajLGNet(cfg).eval();before=state_digest(model)
    saved=replay(model,torch.randn(1,1,16,32))
    def forbidden(*a,**kw):raise AssertionError('encoder must not run')
    original_forward=model.nre.forward;model.nre.forward=forbidden
    try:result=cached_replay(model,saved['features'],saved['logits']['original'])
    finally:model.nre.forward=original_forward
    assert torch.equal(result['original'],saved['logits']['original'])
    assert torch.isfinite(result['centered']).all()
    assert result['centered'].shape==result['original'].shape
    assert state_digest(model)==before
    assert not any(p.grad is not None for p in model.parameters())
