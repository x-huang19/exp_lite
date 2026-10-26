import numpy as np
import torch

from scripts.trajectory_population_audit import describe_sample, distribution, ratio_for_pair
from scripts.v4_mainline_evaluate import correspondence_mass_partition
from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss


def test_population_counts_short_event_outside_center_without_inventing_null():
    event = np.arange(16) == 5  # midpoint is 6, but this cell must be audited
    track = {'component_id': 9, 'f_emit_hz': np.full(16, 5.5), 'active': np.ones(16, bool),
             'weak': event, 'true_off': np.zeros(16, bool)}
    sample = {'metadata': {'line_tracks': [track], 'target_component_id': 9, 'variant': 'B'},
              'ground_truth': torch.zeros(1, 16, 16), 'valid_mask': torch.ones(1, 16, 16)}
    builder = TrajectoryCorrelationLoss([-1, 1], [-1, 0, 1])
    before = describe_sample(sample, builder)
    assert before['event_coarse_cells'] == 1
    assert before['by_raw_lag']['4']['counts']['positive'] == 1
    sample['metadata']['variant'] = 'D'
    track['active'][5] = False
    track['true_off'] = event
    after = describe_sample(sample, builder)
    assert after['pure_off_coarse_cells'] == 0
    assert after['event_valid_negative_frames'] == 1
    assert after['by_raw_lag']['4']['counts']['mixed'] == 1
    assert after['by_raw_lag']['4']['counts']['null'] == 0


def test_pair_weighting_and_disjoint_mass_partition():
    pairs = [{'variants': {'B': {'by_raw_lag': {'4': {'counts': counts}}}}}
             for counts in ({'positive': 1, 'event_cells': 1}, {'positive': 0, 'event_cells': 100})]
    assert distribution([ratio_for_pair(p, 'B', 'positive') for p in pairs])['mean'] == .5
    masses = correspondence_mass_partition([.1, .2, .3, .4], [0., .5, .5, 0.], {0, 1})
    assert masses == {'same_only_mass': .3, 'neighbor_only_mass': .1,
                      'shared_support_mass': .2, 'other_offset_mass': 0.}
    assert np.isclose(sum(masses.values()) + .4, 1.)
