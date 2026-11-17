import copy
import numpy as np
import pytest
from scripts.motion_background_counterfactual import identity


def test_pair_identity_allows_background_power_but_rejects_changed_source():
    meta = {key: 1 for key in ('sample_id','pair_id','variant','seed','noise_seed',
             'requested_snr_db','target_component_id','fade_start_frame','fade_end_frame',
             'background_boost_db','noise_power')}
    meta['background_boost_mask'] = np.array([False,True])
    track = {key:1 for key in ('component_id','role','neighbor_group_id')}
    for key in ('f_emit_hz','amplitude','base_amplitude','fade_gain','active','weak','true_off','unknown','boundary'):
        track[key] = np.array([1,2])
    meta['line_tracks'] = [track]
    other = copy.deepcopy(meta)
    other['background_power'] = 7
    identity(meta,other)
    other['line_tracks'][0]['f_emit_hz'][1] = 3
    with pytest.raises(AssertionError): identity(meta,other)
