#!/usr/bin/env python
"""Paired white-to-colored validation counterfactual at a frozen C threshold."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.motion_abc_evaluate import publish, sha
from scripts.motion_abc_summary import table
from scripts.trajectory_paired_resume import install_vectorized_ota
from scripts.trajectory_readout_results import paired_metrics
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.v4_mainline_evaluate import evaluation_dataset
from src.data.training_batch import SpecLineDataBatch
from src.loss.trajectory_correlation_loss import target_track
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator

WHITE = COLOR = CACHE = OUT = None
THRESHOLD = .7812


def paths(study):
    old = study/'paired_supervision_20261105'
    run = old/'recovery_20261105/recovery_epoch10_20261105/control'
    return old/'control/resolved_config.yaml', run/'lightning_logs/version_0/checkpoints/last.ckpt', run/'evaluation'


def identity(meta_a, meta_b):
    for key in ('sample_id','pair_id','variant','seed','noise_seed','requested_snr_db',
                'target_component_id','fade_start_frame','fade_end_frame','background_boost_db','noise_power'):
        assert meta_a[key] == meta_b[key], key
    assert np.array_equal(meta_a['background_boost_mask'], meta_b['background_boost_mask'])
    a, b = meta_a['line_tracks'], meta_b['line_tracks']
    assert len(a) == len(b)
    for first, second in zip(a,b):
        for field in ('component_id','role','neighbor_group_id'):
            assert first[field] == second[field], field
        for field in ('f_emit_hz','amplitude','base_amplitude','fade_gain','active','weak','true_off','unknown','boundary'):
            assert np.array_equal(first[field],second[field]), field


def init_worker(config, cache, out):
    global WHITE, COLOR, CACHE, OUT
    torch.set_num_threads(1)
    cfg = OmegaConf.load(config)
    WHITE = evaluation_dataset(cfg, 'validation')
    COLOR = evaluation_dataset(cfg, 'validation')
    COLOR.simulation['motion_evidence']['background_type'] = 'colored'
    CACHE, OUT = Path(cache), Path(out)


def prepare_batch(batch_index):
    white = torch.load(CACHE/f'{batch_index:04d}.pt', map_location='cpu')
    colored = []
    records = []
    for offset in range(4):
        idx = 4*batch_index+offset
        replay, item = WHITE[idx], COLOR[idx]
        ref = white['metadata'][offset]
        assert replay.metadata['sample_id'] == ref['sample_id']
        for key in ('network_input','ground_truth','valid_mask'):
            assert torch.equal(getattr(replay,key),white[key][offset]), (idx,key)
        identity(ref,replay.metadata)
        identity(ref,item.metadata)
        assert torch.equal(item.ground_truth,white['ground_truth'][offset])
        assert torch.equal(item.valid_mask,white['valid_mask'][offset])
        assert ref['motion_evidence']['background_type'] == 'white'
        assert item.metadata['motion_evidence']['background_type'] == 'colored'
        rec = {'pair_id':ref['pair_id'], 'variant':ref['variant'],
               'white_background_power':ref['background_power'], 'colored_background_power':item.metadata['background_power'],
               'nominal_noise_power':ref['noise_power'],
               'actual_full_power_delta_db':10*np.log10(item.metadata['background_power']/ref['background_power'])}
        if ref['variant'] == 'B':
            tw,tc = target_track(ref),target_track(item.metadata)
            active = np.asarray(tw['weak']) & np.asarray(tw['active']) & ~np.asarray(tw['unknown']) & ~np.asarray(tw['boundary'])
            # The same target waveform power cancels: delta noise dB = SNR_white - SNR_colored.
            delta = np.asarray(tw['weak_snr_db'],dtype=float)[active] - np.asarray(tc['weak_snr_db'],dtype=float)[active]
            assert len(delta) and np.isfinite(delta).all()
            rec['weak_frame_noise_power_delta_db'] = delta.tolist()
        records.append(rec)
        colored.append(item)
    batch = SpecLineDataBatch.default_collate_fn(colored)
    payload = {k:getattr(batch,k) for k in ('network_input','ground_truth','valid_mask','metadata')}
    torch.save(payload, OUT/f'{batch_index:04d}.pt')
    return records


def prepare(study, scratch, out):
    config, ckpt, evaluation = paths(study)
    assert sha(ckpt) == 'bfe5ff9d15c9321d8dda3270b9f63809af124e14a8d2c7205f29b3300162d90f'
    threshold = json.loads((evaluation/'threshold.json').read_text())
    assert threshold['split'] == 'val' and threshold['threshold'] == THRESHOLD
    cache = evaluation/'cache/validation'
    assert len(list(cache.glob('*.pt'))) == 150
    dest = scratch/'rendered'
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=2, initializer=init_worker, initargs=(str(config),str(cache),str(dest))) as pool:
        records = [row for batch in pool.map(prepare_batch,range(150)) for row in batch]
    assert len(records) == 600 and len({r['pair_id'] for r in records}) == 120
    assert len(list(dest.glob('*.pt'))) == 150
    publish(out/'prepare.json', {'state':'complete', 'pairs':120, 'samples':600, 'threshold':threshold,
            'checkpoint_sha256':sha(ckpt), 'config_sha256':sha(config), 'records':records,
            'weak_frame_power_note':'exact relative noise power in dB from same target per-frame signal power; full power from simulator actual waveform'})


def infer(study, scratch, out):
    config, ckpt, evaluation = paths(study)
    prep = json.loads((out/'prepare.json').read_text())
    assert prep['state'] == 'complete' and sha(ckpt) == prep['checkpoint_sha256'] and sha(config) == prep['config_sha256']
    install_vectorized_ota()
    model = load_model(OmegaConf.load(config),str(ckpt),'cuda:0')
    white = torch.load(evaluation/'cache/validation/0000.pt',map_location='cpu')
    with torch.no_grad():
        replay = model(white['network_input'].to('cuda:0'))['seg'].detach().cpu()
    assert torch.allclose(replay,white['seg'],rtol=1e-5,atol=1e-6)
    max_error = float((replay-white['seg']).abs().max())
    dest = scratch/'prediction';dest.mkdir(exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(150):
            batch = torch.load(scratch/'rendered'/f'{i:04d}.pt',map_location='cpu')
            logits = model(batch['network_input'].to('cuda:0'))['seg'].detach().float().cpu()
            assert torch.isfinite(logits).all()
            batch['seg'] = logits
            torch.save(batch,dest/f'{i:04d}.pt')
            time.sleep(.20)  # Cooperate with existing GPU jobs; no process is stopped.
    publish(out/'inference.json', {'state':'complete','samples':600,'pairs':120,'threshold':THRESHOLD,
            'validation_replay_max_abs_error':max_error,'wall_seconds':time.perf_counter()-start,
            'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'checkpoint_sha256':sha(ckpt)})


def summarize(study, scratch, out):
    config, ckpt, evaluation = paths(study)
    assert json.loads((out/'prepare.json').read_text())['state'] == 'complete'
    assert json.loads((out/'inference.json').read_text())['state'] == 'complete'
    original = paired_metrics(json.loads((evaluation/'validation.json').read_text()))
    white_scenes = {(r['pair_id'],r['variant']):r for r in original['scenes']}
    evaluator = PairedSceneEvaluator(threshold=THRESHOLD)
    h0 = {}
    for i in range(150):
        a = torch.load(evaluation/'cache/validation'/f'{i:04d}.pt',map_location='cpu')
        b = torch.load(scratch/'prediction'/f'{i:04d}.pt',map_location='cpu')
        assert torch.equal(a['ground_truth'],b['ground_truth']) and torch.equal(a['valid_mask'],b['valid_mask'])
        assert [m['sample_id'] for m in a['metadata']] == [m['sample_id'] for m in b['metadata']]
        evaluator.update(b['seg'],b['metadata'])
        for j,meta in enumerate(a['metadata']):
            if meta['variant'] != 'H0': continue
            assert not bool((a['ground_truth'][j] > .5).any())
            valid = a['valid_mask'][j,0] > .5
            counts = {}
            for name,batch in (('control',a),('supervised',b)):
                fp = (batch['seg'][j,0].sigmoid() > THRESHOLD) & valid
                counts[name] = {'fp':int(fp.sum()),'negative_pixels':int(valid.sum()),
                                'low_fp':int(fp[:,:64].sum()),'alarm':int(fp.any())}
            h0[meta['pair_id']] = counts
    colored_scenes = {(r['pair_id'],r['variant']):r for r in evaluator.compute()['scenes']}
    assert len(h0)==120 and len(colored_scenes)==len(white_scenes)==480
    pairs = []
    for pid in sorted(h0):
        row = {'pair_id':pid}
        for name,scenes in (('control',white_scenes),('supervised',colored_scenes)):
            B,C,D,A = (scenes[pid,v] for v in ('B','C','D','A'))
            total = B['weak_frames']+C['weak_frames']
            assert total > 0 and D['off_frames'] > 0
            h = h0[pid][name]
            row[name] = {'weak_recall':(B['weak_hits']+C['weak_hits'])/total,
                'h0_pixel_far':h['fp']/h['negative_pixels'],'h0_alarm':h['alarm'],
                'neighbor_mismatch':C['weak_strong_neighbor_mismatch_ratio'],
                'true_off_false_fill':D['off_false_fill_ratio'],
                'clear_all_line_recall':1-A['unmatched_line_frame_ratio'],
                'all_line_mae_hz':A['frequency_mae_hz']}
        pairs.append(row)
    publish(out/'summary.json', {'state':'complete','analysis':'paired validation counterfactual, not independent test',
            'threshold':THRESHOLD,'pairs':120,'table':table(pairs),'per_pair':pairs,'h0_counts':h0,
            'comparison':'colored minus white; equal mother-scene weight; 10000 paired bootstrap draws',
            'caveat':'same nominal noise power, measured actual total and weak-frame relative power in prepare.json'})


if __name__ == '__main__':
    torch.set_num_threads(2)
    phase = sys.argv[1]
    study,scratch,out = (Path(x).resolve() for x in sys.argv[2:])
    {'prepare':prepare,'infer':infer,'summarize':summarize}[phase](study,scratch,out)
