import numpy as np
import torch
from src.metrics.line_temporal_diagnostics import temporal_scene, motion_geometry


def track(f, active, role='target'):
    n = len(active)
    return dict(component_id=0 if role == 'target' else 1, role=role, neighbor_group_id=0,
                f_emit_hz=[f]*n, active=active, weak=active,
                true_off=[not v for v in active], unknown=[False]*n, boundary=[False]*n)


def metadata(tracks):
    return dict(pair_id='p0', sample_id='p0:C', variant='C', line_tracks=tracks,
                target_component_id=0, frame_shift_ms=1000, frequency_resolution_hz=1.)


def test_off_breaks_gap_and_active_match_consumes_off_candidate():
    target = track(3, [True, True, False, True, True])
    target['f_emit_hz'][2] = 4
    neighbor = track(6, [True]*5, 'background_neighbor')
    scores = torch.full((5, 12), -10.)
    scores[:, 6] = 10.
    out = temporal_scene(scores, metadata([target, neighbor]), .5)
    assert out['lines'][0]['active_frames'] == 4
    assert out['lines'][0]['longest_active_miss_seconds'] == 2
    assert out['off_frames'] == 1 and out['off_hits'] == 0
    assert out['both_hits'] == 0


def test_ambiguous_double_and_strict_threshold():
    scores = torch.full((1, 12), -10.)
    scores[0, 4] = scores[0, 6] = 10.
    out = temporal_scene(scores, metadata([track(4, [True]), track(6, [True], 'background_neighbor')]), .5)
    assert out['both_hits'] == 1 and out['both_confirmed'] == 0
    assert all(t['ambiguous_hits'] == 1 for t in out['lines'])
    out = temporal_scene(torch.zeros_like(scores), metadata([track(4, [True])]), .5)
    assert out['lines'][0]['hits'] == 0


def test_unknown_break_and_empty_scene():
    tr = track(4, [True]*5); tr['unknown'][2] = True
    out = temporal_scene(torch.full((5, 12), -10.), metadata([tr]), .5)
    assert out['lines'][0]['longest_active_miss_seconds'] == 2
    assert temporal_scene(torch.zeros(5, 12), metadata([]), .5)['lines'] == []


def test_motion_scale_off_and_out_of_search():
    tr = track(4, [True]*40); tr['weak'] = [True]+[False]*39
    tr['f_emit_hz'] = np.arange(40)+4
    rows = motion_geometry(metadata([tr]))
    weak = [r for r in rows if r['event'] == 'weak']
    assert [r['lag_seconds'] for r in weak] == [4, 8, 16, 32]
    assert [r['covered'] for r in weak] == [1, 0, 0, 0]
    assert [r['abs_delta_hz'] for r in weak] == [4, 8, 16, 32]
    tr['active'][0] = False; tr['true_off'][0] = True
    rows = motion_geometry(metadata([tr]))
    assert all(r['queries'] == 0 for r in rows if r['event'] == 'weak')
    assert all(r['queries'] == 1 for r in rows if r['event'] == 'true_off')
