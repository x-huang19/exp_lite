import json
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.v4_mainline_evaluate import correspondence_diagnostic,target_track
from scripts.v4_continue_comparison import run_one


def test_short_event_uses_target_id_floor_center_and_actual_null():
    track={'component_id':9,'role':'line','f_emit_hz':np.full(16,11.9),
           'active':np.ones(16,bool),'weak':np.arange(16)==5,'true_off':np.zeros(16,bool)}
    other={'component_id':0,'role':'line','f_emit_hz':np.full(16,25.),
           'active':np.ones(16,bool),'weak':np.zeros(16,bool)}
    meta={'target_component_id':9,'line_tracks':[other,track],'valid_mask':np.ones((16,32)),
          'variant':'B','pair_id':'fixed'}
    assert target_track(meta) is track
    probabilities=np.full((8,8,4,16),1/8,dtype=np.float32)
    result=correspondence_diagnostic(probabilities,meta,np.zeros((16,32),np.float32))
    events=[row for row in result['queries'] if row['query_kind']=='target_event']
    assert len(events)==8
    assert all(row['frame_center']==6 and row['frequency_cell']==5 for row in events)
    assert all(not row['weak'] and row['event_intersects_cell'] for row in events)
    nulls=[row for row in result['queries'] if row['query_kind']=='supervised_null']
    assert nulls and all(row['target_weights'][-1]==1 and row['null_mass']==.125 for row in nulls)


def test_continuation_never_restarts_existing_failed_training(tmp_path):
    args=SimpleNamespace(original=tmp_path/'original',output=tmp_path/'new',original_source=tmp_path/'source')
    name='V4_MAINLINE_A2_seed42'
    original=args.original/name;original.mkdir(parents=True)
    (original/'status.json').write_text(json.dumps({'state':'failed','training_exit_code':1}))
    with pytest.raises(RuntimeError,match='No automatic retraining'):
        run_one(args,'A2',42,4)
    assert not (args.output/name).exists()
