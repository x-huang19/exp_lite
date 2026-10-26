import torch
import numpy as np
import pytest

from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss


@pytest.mark.parametrize("length", [1, 2, 4])
@pytest.mark.parametrize("phase", [0, 1, 2, 3])
def test_short_off_phase_keeps_mixed_cells_ignored(length, phase):
    active = np.ones(24, bool)
    active[8 + phase:8 + phase + length] = False
    meta = [{"line_tracks": [{"f_emit_hz": np.full(24, 5.5), "active": active}]}]
    builder = TrajectoryCorrelationLoss([1], [-1, 0, 1])
    target = torch.zeros(1, 1, 24, 16)
    result = builder.build_targets(meta, target)
    # The one full, aligned four-frame off block supports null. A short or
    # misaligned block remains mixed, regardless of its center-frame state.
    for query in (1, 2, 3):
        blocks = (active[4*query:4*query+4], active[4*(query+1):4*(query+2)])
        mixed = any(block.any() != block.all() for block in blocks)
        if mixed:
            assert result['ignored'][0, 0, query, 2]
            assert result['targets'][0, 0, query, 2].sum() == 0
        elif any(not block.any() for block in blocks):
            assert result['null'][0, 0, query, 2]
    # In contrast a nonzero weak event keeps the same positive physical track.
    meta[0]['line_tracks'][0]['active'] = np.ones(24, bool)
    positive = builder.build_targets(meta, target)
    assert positive['positive'][0, 0, 2, 2]


@pytest.mark.parametrize("excluded", ["boundary", "unknown", "collision"])
def test_shared_builder_excludes_invalid_correspondences(excluded):
    track = {"f_emit_hz": np.full(16, 5.5), "active": np.ones(16, bool)}
    tracks = [track]
    if excluded == "collision":
        tracks.append({"f_emit_hz": np.full(16, 4.5), "active": np.ones(16, bool)})
    else:
        track[excluded] = np.arange(16) == 5
    builder = TrajectoryCorrelationLoss([1], [-1, 0, 1])
    result = builder.build_targets([{"line_tracks": tracks}], torch.zeros(1, 1, 16, 16))
    assert result['ignored'][0, 0, 0, 2]
    assert not result['positive'][0, 0, 0, 2]
    assert not result['null'][0, 0, 0, 2]


@pytest.mark.parametrize("reason", ["mixed", "boundary", "collision", "invalid_mask"])
def test_audit_explains_target_component_without_changing_labels(reason):
    target_track = {"component_id": 9, "f_emit_hz": np.full(16, 5.5),
                    "active": np.ones(16, bool)}
    neighbor = {"component_id": 2, "f_emit_hz": np.full(16, 10.5),
                "active": np.ones(16, bool)}
    valid = torch.ones(1, 1, 16, 16)
    if reason == "mixed":
        target_track['active'][5] = False
    elif reason == "boundary":
        target_track['boundary'] = np.arange(16) == 5
    elif reason == "collision":
        neighbor['f_emit_hz'][4:8] = 4.5
    else:
        valid[0, 0, 5, 5] = 0
    # Deliberately unsorted, non-index IDs: only component 9 is audited.
    meta = [{"target_component_id": 9, "line_tracks": [neighbor, target_track]}]
    builder = TrajectoryCorrelationLoss([-1, 1], [-1, 0, 1])
    truth = torch.zeros_like(valid)
    plain = builder.build_targets(meta, truth, valid)
    audited = builder.build_targets(meta, truth, valid, return_audit=True)
    for key in plain:
        np.testing.assert_array_equal(plain[key], audited[key])
    assert len(audited['audit_queries']) == 2
    record = audited['audit_queries'][1]
    assert record['query_frequency'].tolist() == [2, 2, 2]
    assert record[reason][0]
    assert not audited['positive'][0, 1, 0, 2]


def test_off_component_does_not_label_another_lines_query_as_null():
    # The moving line owns query (t=0, f=1) and has a +1-bin source at t=1.
    # A second component is off at that query, but active at the same frequency
    # in the source frame. It must not add a null label over the moving line's
    # positive correspondence.
    probs = torch.full((1, 1, 4, 2, 3), 0.0025, requires_grad=True)
    with torch.no_grad():
        probs[:, :, -1] = 0.9925
        probs[:, :, 2, 0, 1] = 0.9925  # offset +1, query t=0/f=1
        probs[:, :, -1, 0, 1] = 0.0025

    tracks = [
        {
            "f_emit_hz": [1., 2.],
            "active": [True, True],
        },
        {
            "f_emit_hz": [1., 1.],
            "active": [False, True],
        },
    ]
    metadata = [{"line_tracks": tracks}]
    target = torch.zeros(1, 1, 2, 3)
    valid = torch.ones_like(target)

    loss, logs = TrajectoryCorrelationLoss([1], [-1, 0, 1], stride=(1, 1))(
        probs, metadata, target, valid
    )

    assert logs["corr/positive_count"].item() == 1
    assert logs["corr/null_count"].item() == 1  # one balanced background null
    assert loss.item() < 0.02
    loss.backward()
    assert torch.isfinite(probs.grad).all()


def test_edge_soft_target_uses_only_reader_support_and_empty_h0_is_valid():
    # Query cell 2 is the last cell; +1 interpolation is outside the forward
    # reader, although actual source frequency remains inside cell 2.
    probs = torch.full((1,1,4,2,3), .25)
    meta = [{'line_tracks': [{'f_emit_hz': [4.1,5.5], 'active': [True,True]}]}]
    target = torch.zeros(1,1,2,6)
    loss,logs,details = TrajectoryCorrelationLoss([1],[-1,0,1],stride=(1,2))(
        probs,meta,target,return_targets=True)
    assert details['targets'][0,0,0,2].tolist() == [0.,1.,0.,0.]
    assert torch.isfinite(loss)
    loss,_ = TrajectoryCorrelationLoss([1],[-1,0,1],stride=(1,2))(
        probs,[{'line_tracks':[]}],target)
    assert torch.isfinite(loss)
