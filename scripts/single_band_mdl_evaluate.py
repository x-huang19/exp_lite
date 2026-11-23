"""Evaluate the trained MDL arm with resumable candidate inference."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts import single_band_mdl_baseline as mdl
from scripts import single_band_paper_evaluate as paper
from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_scale_evaluate_fast import ParallelRows
from src.metrics import single_band_stages as stages
import query3d.baselines.multiple_deeplofargram.model as native


GRADIENT_BATCH = 16


@torch.enable_grad()
def predict_one(model, sample):
    """Evaluate the native score derivative through each ROI's own pooling row."""
    layers = {}

    def capture_features(_module, _inputs, features):
        layers["features"] = features
        layers["leaf"] = features.detach().requires_grad_()
        return layers["leaf"]

    def capture_logits(_module, _inputs, logits):
        layers["logits"] = logits

    def pool_rows(features, boxes, image_size, size):
        height, width = features.shape[-2:]
        scale = features.new_tensor([width,height,width,height]) / image_size
        rows = []
        for x0,y0,x1,y1 in torch.floor(boxes[0].detach()*scale+.5).long().tolist():
            x0,y0 = min(max(x0,0),width-1),min(max(y0,0),height-1)
            x1,y1 = min(max(x1,x0),width-1),min(max(y1,y0),height-1)
            rows.append(F.adaptive_max_pool2d(features[:,:,y0:y1+1,x0:x1+1],size))
        pooled = torch.cat(rows) if rows else features.new_empty((0,features.shape[1],size,size))
        layers.update(rows=rows, pooled=pooled.detach().requires_grad_())
        return layers["pooled"]

    x = (torch.as_tensor(mdl.image(sample), device='cuda', dtype=torch.float32)[None, None] / 255).requires_grad_()
    original_pool = native.roi_pool
    handles = [model.backbone.register_forward_hook(capture_features),model.roi_cls.register_forward_hook(capture_logits)]
    try:
        native.roi_pool = pool_rows
        outputs, _ = model(x, confidence=.001, nms_iou=.8, maximum_detections=100)
    finally:
        native.roi_pool = original_pool
        for handle in handles:
            handle.remove()
    output = outputs[0]
    boxes, scores = output['boxes'].detach(), output['scores']
    if not len(scores):
        return mdl.response_candidates([])
    # Kept scores depend on independent ROI head rows. The Jacobian with
    # respect to logits recovers NMS routing even when scores are equal.
    mapping = torch.autograd.grad(scores,layers['logits'],torch.eye(len(scores),device=x.device),
                                  retain_graph=True,is_grads_batched=True)[0][:,:,0]
    strengths, index = mapping.abs().max(1)
    has_derivative = strengths.gt(0).tolist()
    indices = index.tolist()
    pooled_grad = torch.autograd.grad(scores.sum(),layers['pooled'])[0]
    physical_boxes = boxes.cpu().numpy()
    score_values = scores.detach().cpu().numpy()
    lo = boxes[:, :2].floor().long().clamp(0, 255).tolist()
    hi = boxes[:, 2:].ceil().long().clamp(1, 256).tolist()
    proposals = []
    for start in range(0, len(scores), GRADIENT_BATCH):
        end = min(start + GRADIENT_BATCH, len(scores))
        feature_gradients = []
        for i in range(start,end):
            row = indices[i]
            feature_gradients.append(torch.autograd.grad(layers['rows'][row],layers['leaf'],
                                     grad_outputs=pooled_grad[row:row+1])[0] if has_derivative[i]
                                     else torch.zeros_like(layers['leaf']))
        gradients = torch.autograd.grad(layers['features'],x,torch.stack(feature_gradients),
                                        retain_graph=end < len(scores),is_grads_batched=True)[0][:,0,0]
        for i, derivative in enumerate(gradients, start):
            x0, y0 = lo[i]
            x1, y1 = hi[i]
            if x1 <= x0 or y1 <= y0:
                continue
            probability = native.response_probability(derivative[y0:y1, x0:x1], model.cfg['recovery_tau'],
                                                       model.cfg['recovery_epsilon'])
            proposals.append(dict(probability=probability.cpu().numpy(), score=float(score_values[i]),
                                  bounds=(x0,y0,x1,y1), box=physical_boxes[i].tolist()))
    return mdl.response_candidates(proposals)


def frozen_identity(formal, arm, tracker):
    locked, training = paper.freeze_identity(formal, arm, mdl, tracker)
    for name, digest in training['mdl_source'].items():
        source = mdl.QUERY_ROOT / 'src/query3d/baselines/multiple_deeplofargram' / name
        if sha(source) != digest:
            raise ValueError(f'MDL model dependency changed: {source}')
    if sha(mdl.CONFIG) != training['mdl_config']:
        raise ValueError('MDL config differs from the training run')
    locked.update(evaluation_sha256=sha(Path(__file__)), derivative_batch=GRADIENT_BATCH)
    return locked, training


def cache_folder(root, role, update):
    return root / role / f'step-{update}'


def bundle(lock, checkpoint):
    return dict(identity=lock, checkpoint_sha256=checkpoint)


def state(arm, role, update, lock):
    if role == 'validation':
        if (arm/'best.json').exists() or update not in paper.frozen.CHECKPOINTS:
            raise ValueError('validation update outside unlocked checkpoint grid')
        return update, None
    best = paper.read(arm/'best.json')
    if update is not None or not best['budget_pass'] or any(best[k] != v for k, v in lock.items()):
        raise ValueError('test requires the validation operating-point lock')
    return best['update'], best


def metadata(directory, value):
    p = directory/'identity.json'
    publish(p, value)
    if paper.read(p) != value:
        raise ValueError('inference cache identity differs')


def infer(args, locked, training):
    update, best = state(args.arm_dir, args.role, args.update, locked)
    directory = args.formal / 'data' / args.role
    manifest = directory/'manifest.json'
    if sha(manifest) != locked[f'{args.role}_manifest_sha256']:
        raise ValueError('manifest differs from evaluation lock')
    records = paper.read(manifest)[args.shard::args.shards]
    cached = cache_folder(args.cache, args.role, update)
    cached.mkdir(parents=True, exist_ok=True)
    model = mdl.build().eval().requires_grad_(False)
    checkpoint = paper.load_weights(model, args.arm_dir, update, training,
                                    None if best is None else best['checkpoint_sha256'])
    metadata(cached, bundle(locked, checkpoint))
    start = time.monotonic()
    new = 0
    for i, row in enumerate(records, 1):
        dest = cached/(row['key']+'.npz')
        if not dest.exists():
            view = row['views'][0]
            source = directory/view['file']
            if sha(source) != view['sha256']:
                raise ValueError(f'model view changed: {source}')
            (hz, prob, is_pixel), boxes = predict_one(model, mdl.load(source))
            if not is_pixel or hz.shape != (256, 256) or prob.shape != hz.shape:
                raise ValueError('invalid MDL candidate grid')
            with NamedTemporaryFile(dir=cached, suffix='.npz', delete=False) as f:
                temporary = Path(f.name)
                np.savez_compressed(f,hz=hz,prob=prob,
                                    boxes=np.asarray([r['box'] for r in boxes], np.float32).reshape(-1,4),
                                    bounds=np.asarray([r['bounds'] for r in boxes], np.int16).reshape(-1,4),
                                    box_scores=np.asarray([r['score'] for r in boxes], np.float32))
            temporary.replace(dest)
            new += 1
        if i in (1, len(records)) or i % 100 == 0:
            print(args.role,update,f'shard {args.shard}/{args.shards}',i,len(records),
                  'new',new,'seconds',round(time.monotonic()-start,1),
                  'peak_GiB',round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)


def cached_predictions(directory, records, expected):
    if paper.read(directory/'identity.json') != expected:
        raise ValueError('candidate cache provenance differs')
    if {p.stem for p in directory.glob('*.npz')} != {row['key'] for row in records}:
        raise ValueError('candidate cache does not contain exactly the frozen mothers')
    predictions = []
    for row in records:
        with np.load(directory/(row['key']+'.npz'),allow_pickle=False) as obj:
            hz, prob = obj['hz'], obj['prob']
        if hz.shape != (256,256) or prob.shape != hz.shape:
            raise ValueError('invalid cached candidate grid')
        predictions.append((hz,prob,True))
    return predictions


def locked_checkpoint(arm, update):
    p = arm/f'step-{update}.pt'
    expected = p.with_suffix('.pt.sha256').read_text().strip()
    if sha(p) != expected:
        raise ValueError(f'checkpoint digest mismatch: {p}')
    return expected


def score(args, locked, pool):
    directory = args.formal/'data'/args.role
    records, samples = paper.frozen.corpus(directory)
    if len(records) != 4640 or sum(not r['native_background_unknown'] for r in samples) != 2160:
        raise ValueError('unexpected number of mothers or complete labels')
    if args.role == 'test':
        update, best = state(args.arm_dir,args.role,None,locked)
        checkpoint = locked_checkpoint(args.arm_dir,update)
        if checkpoint != best['checkpoint_sha256']:
            raise ValueError('test checkpoint changed')
        predictions = cached_predictions(cache_folder(args.cache,args.role,update),records,bundle(locked,checkpoint))
        rows = pool(predictions,best['threshold'],samples,records,diagnostics=True)
        controls = paper.complete_controls(rows,samples,predictions,best['threshold'])
        groups = defaultdict(list)
        for row in rows:
            groups[f'{row["group"]}/{row["background"]}'].append(row)
        total = paper.frozen.totals(rows)
        publish(args.arm_dir/'test.json',dict(best=best,test_manifest_sha256=locked['test_manifest_sha256'],
                total=total,budget_pass=total['false_tracks']<=540,controls=controls,
                groups={k:paper.frozen.totals(v) for k,v in groups.items()},rows=rows))
        return
    history = []
    for update in paper.frozen.CHECKPOINTS:
        checkpoint = locked_checkpoint(args.arm_dir,update)
        predictions = cached_predictions(cache_folder(args.cache,args.role,update),records,bundle(locked,checkpoint))
        max_prob = max(float(prob.max()) for _,prob,_ in predictions)
        for threshold in reversed(paper.frozen.THRESHOLDS):
            rows = pool(predictions,threshold,samples,records,false_limit=540)
            result = dict(update=update,threshold=threshold,checkpoint_sha256=checkpoint,budget_pass=rows is not None)
            if rows is not None:
                result.update(reference=paper.frozen.totals([r for r in rows if r['group']!='challenge']),
                              total=paper.frozen.totals(rows),has_gated_candidates=max_prob>threshold)
            history.append(result)
        pool.close()
        del predictions
    best = max((r for r in history if r['budget_pass']),key=lambda r:
               paper.validation_rank(r['reference'],r['total'],r['threshold'],r['update']))
    publish(args.arm_dir/'validation.json',history)
    publish(args.arm_dir/'best.json',{**best,**locked,'false_limit':540})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('infer','score'))
    parser.add_argument('role',choices=('validation','test'))
    for name in ('formal','arm-dir','tracker-lock','cache'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--update',type=int)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--workers',type=int,default=12)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.workers < 1:
        parser.error('invalid shard or CPU worker configuration')
    torch.set_num_threads(1)
    locked, training = frozen_identity(args.formal,args.arm_dir,args.tracker_lock)
    if args.stage=='infer':
        infer(args,locked,training)
    else:
        target = args.arm_dir/('best.json' if args.role=='validation' else 'test.json')
        if target.exists():
            parser.error(f'evaluation already completed: {target}')
        pool = ParallelRows(args.workers)
        try:
            score(args,locked,pool)
        finally:
            pool.close()


if __name__=='__main__':
    main()
