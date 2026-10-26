import torch
from scripts.trajectory_mechanism_check import replay, raw_geometry
from scripts.trajectory_coordinate_probe import state_digest
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from tests.test_bi_eg_traj_lg_forward import _tiny_config


def test_replays_use_same_features_and_restore_hooks():
    torch.manual_seed(31)
    cfg = _tiny_config()
    cfg.pglg['experiment_variant'] = 'A2'
    model = BiEGTrajLGNet(cfg).eval()
    before = state_digest(model)
    result = replay(model, torch.randn(1, 1, 16, 32))
    assert result['identity_replay_max_abs'] == 0
    assert result['lag_and_drift_unchanged']
    assert set(result['logits']) == {'original', 'identity', 'offset0', 'residual0'}
    bottleneck, skips = result['features']['decoder']
    skips[1] = result['features']['drift']
    with torch.no_grad():
        expected = model.seg_head(model.decoder(bottleneck, skips))
    assert torch.equal(expected, result['logits']['residual0'])
    assert state_digest(model) == before
    assert not any(p.grad is not None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_geometry_uses_valid_nonweak_sources_and_actual_event_phase():
    length = 40
    target = {'component_id': 11, 'role': 'target', 'f_emit_hz': [20+i*.2 for i in range(length)],
              'active': [True]*length, 'unknown': [False]*length,
              'boundary': [False]*length, 'weak': [False]*length}
    target['weak'][1] = True
    neighbor = dict(target, component_id=19, role='background_neighbor',
                    f_emit_hz=[30+i*.2 for i in range(length)])
    metadata = {'target_component_id': 11, 'line_tracks': [neighbor, target]}
    rows, center = raw_geometry(metadata)
    assert not center and rows
    assert all(r['source'] == r['frame']+r['lag'] for r in rows)
    assert any(r['cross_cell'] and not r['overlap'] for r in rows)
    target['unknown'] = [True]*length
    assert raw_geometry(metadata)[0] == []
