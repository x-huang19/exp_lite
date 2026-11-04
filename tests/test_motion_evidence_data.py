import numpy as np
import pytest
from src.data.preprocess.spec_augment import generate_spec_v4_mainline


def test_opt_in_pair_preserves_weak_off_and_shared_background():
    config={'transition_probability':1.,'neighbor_side':'balanced',
            'neighbor_independent_probability':1.,'background_type':'nonstationary'}
    kw={'seed':313,'n_frames':64,'num_lines_type':'S','cluster_config':{'enabled':False},
        'dynamics_version':'compact_motion_v1','fade_frames':(8,), 'motion_evidence':config}
    samples={v:generate_spec_v4_mainline(variant=v,**kw) for v in ('A','B','C','D','H0')}
    metas={v:x[2] for v,x in samples.items()}
    assert len({m['fade_start_frame'] for m in metas.values()})==1
    assert len({m['noise_seed'] for m in metas.values()})==1
    assert np.ptp([m['background_power'] for m in metas.values()])<1e-8
    tracks={v:next(t for t in metas[v]['line_tracks'] if t['role']=='target') for v in ('A','B','C','D')}
    for v in ('B','C','D'):assert np.array_equal(tracks['A']['f_emit_hz'],tracks[v]['f_emit_hz'])
    weak=tracks['B']['weak'];off=tracks['D']['true_off'];assert weak.sum()==off.sum()==8
    assert tracks['B']['active'][weak].all() and (tracks['B']['amplitude'][weak]>0).all()
    assert not tracks['D']['active'][off].any() and (tracks['D']['amplitude'][off]==0).all()
    assert not metas['H0']['line_tracks'] and not samples['H0'][1].any()
    assert metas['C']['motion_evidence']['neighbor_independent_requested']


def test_empty_opt_in_preserves_legacy_output_exactly():
    kw={'seed':91,'n_frames':32,'num_lines_type':'S','cluster_config':{'enabled':False},'variant':'C'}
    a=generate_spec_v4_mainline(**kw);b=generate_spec_v4_mainline(**kw,motion_evidence={})
    assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
    assert 'motion_evidence' not in a[2] and 'motion_evidence' not in b[2]
    assert all(np.array_equal(x['f_emit_hz'],y['f_emit_hz']) for x,y in zip(a[2]['line_tracks'],b[2]['line_tracks']))


def test_invalid_new_modes_fail_before_generation():
    with pytest.raises(ValueError):generate_spec_v4_mainline(motion_evidence={'neighbor_side':'unknown'})
