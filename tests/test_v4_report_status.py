import json
from scripts.v4_mainline_run import write_report


def test_unverified_external_and_report_history(tmp_path):
    source = tmp_path/'original'
    run = source/'V4_MAINLINE_A2_seed42';run.mkdir(parents=True)
    (run/'status.json').write_text(json.dumps({'run':run.name,'rung':'A2','seed':42,'state':'complete'}))
    output = tmp_path/'followup'
    write_report(source,output)
    first = (output/'results.md').read_text()
    payload = json.loads((output/'unified_results.json').read_text())
    assert payload['rows'][0]['state'] == 'incomplete_artifacts'
    assert payload['external_validation']['cau']['state'] == 'unverified'
    assert not (source/'results.md').exists()
    (output/'external_status.json').write_text(json.dumps({'cau':{'state':'queued','blocker':'GPU4/5 owned by original queue','evidence':['queue.json']}}))
    write_report(source,output)
    assert len(list((output/'report_history').glob('*/results.md'))) == 2
    assert first in [p.read_text() for p in (output/'report_history').glob('*/previous_results.md')]
