import torch

from scripts.single_band_fldnet_baseline import binary_targets, local_structure_loss
from src.module.FLDNet import CompositeLoss


def test_masked_local_matches_fldnet_for_complete_image():
    torch.manual_seed(42)
    logits = torch.randn(2, 12, 12)
    target = torch.zeros_like(logits, dtype=torch.bool)
    target[:, 4:8, 5] = True
    expected = CompositeLoss()(logits, target.float())
    actual = local_structure_loss(logits, target, torch.ones_like(target))
    torch.testing.assert_close(actual, expected)


def test_unknown_region_is_excluded_from_both_pair_sides():
    logits = torch.randn(1, 12, 12, requires_grad=True)
    target = torch.zeros_like(logits, dtype=torch.bool)
    target[0, 6, 6] = True
    known = torch.zeros_like(target)
    known[0, 6, 6] = True
    value = local_structure_loss(logits, target, known)
    value.backward()
    assert torch.count_nonzero(logits.grad[~known]) == 0


def test_real_background_only_known_at_valid_injected_centers():
    batch = dict(
        f_hz=torch.tensor([[[40.6, 41.0], [40.6, 41.1]]]),
        position_valid=torch.tensor([[[True, True], [True, False]]]),
        activity=torch.ones(1, 2, 2, dtype=torch.bool),
        present=torch.ones(1, 2, dtype=torch.bool),
        valid=torch.ones(1, 2, 256, dtype=torch.bool),
        native_background_unknown=torch.tensor([True]),
    )
    target, known = binary_targets(batch)
    assert target.sum() == known.sum() == 2
    assert target[0, 0, 11] and target[0, 1, 11]
