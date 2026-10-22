import torch

from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss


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
