#!/usr/bin/env python
"""Fixed pairwise ridge probe; pair-grouped CV and paired-label permutation."""
import json
from pathlib import Path
import sys
import numpy as np


def main(root,swap):
    assert (root/'complete.json').exists() and (swap/'complete.json').exists()
    rows=json.loads((root/'records.json').read_text())['rows'];prior=json.loads((swap/'evidence.json').read_text())['results']
    swaps={r['pair']['pair_id']:r for r in prior};assert len(rows)==len(swaps)==32
    feats=np.load(root/'l5_local_features.npz');rng=np.random.default_rng(20261113);result={}
    folds=np.asarray([r['fold'] for r in rows]);assert set(folds)=={0,1,2,3} and all((folds==i).sum()==8 for i in range(4))
    signs=rng.choice(np.array([-1.,1.]),size=(4096,32));bootstrap_idx=rng.integers(0,32,size=(10000,32))
    for arm in ('control','supervised'):
        x=feats[arm];assert x.shape==(32,2,512) and np.isfinite(x).all()
        predictions=np.zeros(32); operators=[]
        for fold in range(4):
            train=np.flatnonzero(folds!=fold);test=np.flatnonzero(folds==fold)
            # Symmetric normalization uses training pairs only; no label-dependent tuning.
            scale=x[train].reshape(-1,512).std(axis=0).clip(min=1e-6)
            delta=(x[:,0]-x[:,1])/scale
            ktrain=delta[train]@delta[train].T/512.
            ktest=delta[test]@delta[train].T/512.
            operator=np.linalg.solve((ktrain+np.eye(len(train))).T,ktest.T).T
            predictions[test]=operator@np.ones(len(train));operators.append((train,test,operator))
        pair_score=(predictions>0).astype(float)+.5*(predictions==0)
        observed=float(pair_score.mean());null=np.empty(4096)
        for i,s in enumerate(signs):
            perm=np.empty(32)
            for train,test,op in operators:perm[test]=(op@s[train])*s[test]
            null[i]=np.mean((perm>0)+.5*(perm==0))
        p=float((1+np.sum(null>=observed))/(len(null)+1))
        ci=np.quantile(pair_score[bootstrap_idx].mean(1),[.025,.975]).tolist()
        distances=np.linalg.norm(x[:,0]-x[:,1],axis=1)
        swap_changes=[]
        for record in rows:
            pair=swaps[record['pair']['pair_id']]['arms'][arm]['variants'];effects=[]
            for v in ('B','D'):
                local=pair[v]['local'];effects.append(abs(np.mean([z['swapped_logit']-z['original_logit'] for z in local])))
            swap_changes.append(np.mean(effects))
        swap_changes=np.asarray(swap_changes)
        corr=float(np.corrcoef(distances,swap_changes)[0,1]) if distances.std() and swap_changes.std() else None
        result[arm]={'heldout_pair_ranking_accuracy':observed,'correct_pairs':int((predictions>0).sum()),
          'incorrect_pairs':int((predictions<0).sum()),'ties':int((predictions==0).sum()),
          'permutation_p_one_sided':p,'permutations':len(null),'conditional_pair_bootstrap_ci95':ci,
          'local_difference_l2_median':float(np.median(distances)),
          'local_difference_norm_vs_swap_effect_pearson':corr,
          'rows':[{'pair_id':r['pair']['pair_id'],'fold':int(folds[i]),'lag':r['pair']['lag_seconds'],
                   'direction':r['pair']['direction'],'heldout_margin':float(predictions[i]),
                   'local_difference_l2':float(distances[i]),'mean_absolute_swap_logit_effect':float(swap_changes[i])}
                  for i,r in enumerate(rows)]}
    output={'pairs':32,'features':'512 channels at L5 floor(q/16), floor(f(q)/8)',
      'probe':'pairwise ridge, K=standardized delta dot product/512, regularization=1, intercept=0',
      'folds':'four folds by predetermined replicate; each test fold has one of each lag/direction',
      'permutation':'4096 random within-pair label flips; one-sided heldout pair accuracy >= observed; seed20261113',
      'uncertainty':'pair bootstrap on fixed held-out predictions; does not refit probe and ignores training-fold uncertainty',
      'limits':'two model arms exploratory; linear probe only; pair position uses ground truth offline; GroupNorm/global confounding; full stress inputs not historically saved',
      'arms':result}
    out=root/'probe_summary.json';assert not out.exists();out.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({**{k:v for k,v in output.items() if k!='arms'},'arms':{a:{k:v for k,v in x.items() if k!='rows'} for a,x in result.items()}},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
