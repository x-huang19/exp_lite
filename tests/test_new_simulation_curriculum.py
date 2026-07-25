from src.callbacks.new_simulation_curriculum import NewSimulationCurriculumCallback


def test_offline_mixed_subset_preserves_requested_h0_ratio():
    items = [[f"h0-{i}", "label", True] for i in range(20)]
    items += [[f"h1-{i}", "label", False] for i in range(80)]
    selected = NewSimulationCurriculumCallback._stratified_subset(items, 40, 0.10, 123)
    assert len(selected) == 40
    assert sum(item[2] is True for item in selected) == 4
