from pathlib import Path

from scripts.trajectory_position_experiment import artifact_path


def test_frozen_source_location_does_not_change_artifact_root():
    run = Path('/huangxian/cds/exp_lite/runs/trajectory_feasibility_20261023/position_supervision_20261026')
    for mount in ['/data/gpfs/huangxian/cds/exp_lite', '/gpfs/home/huangxian/cds/exp_lite', '/huangxian/cds/exp_lite']:
        assert artifact_path(run, mount+'/runs/old/metrics.json') == Path('/huangxian/cds/exp_lite/runs/old/metrics.json')
    assert artifact_path(run, '/unrelated/file.json') == Path('/unrelated/file.json')
