from itertools import product

import numpy as np

from scripts.single_band_frame_detection import (
    add_breakpoints, cumulative_above, evaluate, match_frame, pick_threshold, prepare, score_scene,
)


def test_assign_maximum_count_then_total_distance_then_order():
    assert match_frame(np.array([[.1,.7],[.2,.8]])).tolist() == [1,0]
    assert match_frame(np.array([[.25,.50],[.25,.50]])).tolist() == [0,1]
    assert match_frame(np.array([[.75],[.75]])).tolist() == [0,-1]
    assert match_frame(np.array([[.751]])).tolist() == [-1]


def test_score_breakpoints_match_direct_with_unknown_slots_and_ties():
    record = dict(key="test", background="synthetic", request=dict(line_count=2,group="visible"))
    active = np.zeros((2,256),dtype=bool)
    active[:,0] = True
    valid = active.copy()
    valid[1] = False
    limits = np.zeros((2,256,2))
    limits[1,0] = (49.95,50.2)
    hz = np.full((3,256),np.nan)
    hz[:,0] = (50.4,50.1,65.)
    score = np.zeros_like(hz)
    score[:,0] = (.9,.8,.8)
    scene = prepare(record,dict(activity=active,position_valid=valid,
        f_hz=np.broadcast_to([[50.],[50.2]],(2,256)),
        position_interval_hz=limits,native_background_unknown=False),hz,score)
    grid = np.array([0.,.8,.9,1.])
    tp = np.zeros(len(grid),dtype=np.int64)
    fp = np.zeros_like(tp)
    add_breakpoints(scene,grid,tp,fp)
    tps,fps = cumulative_above(tp),cumulative_above(fp)
    assert tps.tolist() == [1,1,0,0]
    assert fps.tolist() == [2,0,0,0]
    assert [(score_scene(scene,p)["hit"],score_scene(scene,p)["fp"]) for p in grid] == list(zip(tps,fps))
    assert score_scene(scene,0.)["duplicates"] == 1
    assert grid[pick_threshold(grid,tps,fps,cap=0)] == .8


def test_multiline_match_agrees_with_exhaustive_assignment():
    draw = np.random.default_rng(11)
    for lines, count in ((3, 2), (5, 5), (6, 4)):
        for _ in range(8):
            distance = draw.choice([.1, .2, .75, .751, np.inf], (lines, count))
            choices = [[-1, *np.flatnonzero(row <= .75)] for row in distance]

            def objective(columns):
                pairs = [(i, j) for i, j in enumerate(columns) if j >= 0]
                return -len(pairs), sum(distance[i, j] for i, j in pairs)

            optimum = min(objective(columns) for columns in product(*choices)
                          if len(set(j for j in columns if j >= 0)) == sum(j >= 0 for j in columns))
            matched = match_frame(distance)
            np.testing.assert_allclose(objective(matched), optimum)
            assert len(set(matched[matched >= 0])) == sum(matched >= 0)
            assert (distance[np.flatnonzero(matched >= 0), matched[matched >= 0]] <= .75).all()


def test_multiline_score_counts_one_match_per_truth_and_ignores_unknown():
    truth = np.broadcast_to(np.arange(50., 80., 5.)[:, None], (6, 256))
    active = np.zeros_like(truth, dtype=bool)
    active[:, 0] = True
    valid = active.copy()
    valid[-1] = False
    sample = dict(f_hz=truth, activity=active, position_valid=valid,
                  position_interval_hz=truth[..., None] + [-.5, .5],
                  native_background_unknown=False)
    hz = np.full((8, 256), np.nan)
    hz[:, 0] = [*truth[:, 0], 50.1, 100.]
    record = dict(key="many", background="synthetic", request=dict(line_count=6, group="visible"))
    summary, _ = evaluate([record], [sample], [(hz, np.ones_like(hz))], threshold=.5)
    assert summary["multiple"] == summary["overall"]
    assert [summary["overall"][k] for k in ("points", "hit", "fp", "duplicates")] == [5, 5, 2, 1]
