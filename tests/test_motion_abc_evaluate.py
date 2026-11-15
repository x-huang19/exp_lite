import json

import pytest

from scripts.motion_abc_evaluate import publish
from scripts.motion_abc_summary import table


def test_publish_does_not_replace_frozen_thresholds(tmp_path):
    target = tmp_path/'thresholds.json'
    publish(target, {'threshold': 0.75})
    with pytest.raises(FileExistsError):
        publish(target, {'threshold': 0.25})
    assert json.loads(target.read_text()) == {'threshold': 0.75}


def test_pair_bootstrap_uses_only_pairs_with_both_observations():
    rows = [{'control': {'x': 0.0}, 'supervised': {'x': 1.0}},
            {'control': {'x': None}, 'supervised': {'x': 99.0}},
            {'control': {'x': 2.0}, 'supervised': {'x': 3.0}}]
    result = table(rows)[0]
    assert result['pairs'] == 2
    assert result['delta'] == 1.0
    assert result['ci95'] == [1.0, 1.0]
