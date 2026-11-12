"""Positive-only supervision of the exact offset probabilities used by A2."""
import numpy as np
import torch

try:
    from src.loss.offset_positive_numba import fill as _fill_compiled
except ImportError:
    _fill_compiled = None


class OffsetPositiveLoss:
    """Soft physical displacement, with conservative component ambiguity masks.

    Query cells use the nearest nominal convolution anchor. Target offsets use
    the continuous source coordinate relative to that anchor. This differs
    from both continuous displacement and a difference of floored cells.
    Triangular support describes a feature-grid interpolation hypothesis, not
    a claim about physical separation of acoustic components.
    """
    def __init__(self,lags,offsets,stride=(4,2)):
        self.lags=tuple(int(v) for v in lags);self.offsets=tuple(int(v) for v in offsets)
        self.st,self.sf=map(int,stride)
        if self.st<=0 or self.sf<=0 or not self.offsets or tuple(sorted(self.offsets))!=self.offsets:
            raise ValueError('invalid lag/offset coordinates')

    def targets(self,metadata,shape):
        if _fill_compiled is None:
            return self._reference_targets(metadata,shape)
        b,nlag,nout,tc,fc=shape
        if nlag!=len(self.lags) or nout!=len(self.offsets):raise ValueError('offset probability shape mismatch')
        if metadata is None or len(metadata)!=b:raise ValueError('one metadata record per sample is required')
        labels=np.zeros((b,nlag,nout,tc,fc),dtype=np.float32);mask=np.zeros((b,nlag,tc,fc),dtype=bool)
        counts=np.zeros(8,dtype=np.int64);frames=tc*self.st
        for bi,item in enumerate(metadata):
            if item is None or 'line_tracks' not in item:raise ValueError('missing line_tracks metadata')
            tracks=item['line_tracks']
            if not tracks:continue
            valid=np.asarray(item.get('valid_mask'),dtype=bool)
            if valid.shape!=(frames,fc*self.sf):raise ValueError('metadata valid_mask shape mismatch')
            origin=float(item.get('frequency_origin_hz',0.))
            if float(item.get('frequency_resolution_hz',1.))!=1.:raise ValueError('expected 1Hz input grid')
            rows=[]
            for track in tracks:
                freq=np.asarray(track['f_emit_hz'],dtype=np.float64);active=np.asarray(track['active'],dtype=bool)
                unknown=np.asarray(track['unknown'],dtype=bool);boundary=np.asarray(track['boundary'],dtype=bool)
                if any(len(x)!=frames for x in (freq,active,unknown,boundary)):raise ValueError('track length mismatch')
                if not np.isfinite(freq).all():raise ValueError('track frequencies must be finite')
                rows.append((freq,active,unknown,boundary))
            arrays=[np.stack([r[i] for r in rows]) for i in range(4)]
            _fill_compiled(*arrays,valid,origin,np.asarray(self.lags,dtype=np.int64),
                           np.asarray(self.offsets,dtype=np.int64),self.st,self.sf,labels[bi],mask[bi],counts)
        counts[1]=int(mask.sum())
        keys=('candidate','positive','mixed_or_inactive','unknown_or_boundary','invalid_mask',
              'query_conflict','source_conflict','outside_search')
        return labels,mask,dict(zip(keys,map(int,counts)))

    def _reference_targets(self,metadata,shape):
        b,nlag,nout,tc,fc=shape
        if nlag!=len(self.lags) or nout!=len(self.offsets):raise ValueError('offset probability shape mismatch')
        if metadata is None or len(metadata)!=b:raise ValueError('one metadata record per sample is required')
        labels=np.zeros((b,nlag,nout,tc,fc),dtype=np.float32);mask=np.zeros((b,nlag,tc,fc),dtype=bool)
        reasons={'candidate':0,'positive':0,'mixed_or_inactive':0,'unknown_or_boundary':0,'invalid_mask':0,
                 'query_conflict':0,'source_conflict':0,'outside_search':0}
        offsets=np.asarray(self.offsets,dtype=np.float64);frames=tc*self.st
        for bi,item in enumerate(metadata):
            if item is None or 'line_tracks' not in item:raise ValueError('missing line_tracks metadata')
            tracks=item['line_tracks']
            if not tracks:continue
            valid=np.asarray(item.get('valid_mask'),dtype=bool)
            if valid.shape!=(frames,fc*self.sf):raise ValueError('metadata valid_mask shape mismatch')
            origin=float(item.get('frequency_origin_hz',0.))
            if float(item.get('frequency_resolution_hz',1.))!=1.:raise ValueError('expected 1Hz input grid')
            rows=[]
            for track in tracks:
                freq=np.asarray(track['f_emit_hz'],dtype=np.float64);active=np.asarray(track['active'],dtype=bool)
                unknown=np.asarray(track['unknown'],dtype=bool);boundary=np.asarray(track['boundary'],dtype=bool)
                if any(len(x)!=frames for x in (freq,active,unknown,boundary)):raise ValueError('track length mismatch')
                if not np.isfinite(freq).all():raise ValueError('track frequencies must be finite')
                rows.append((freq,active,unknown,boundary))
            for owner,(freq,active,unknown,boundary) in enumerate(rows):
                for qt in range(tc):
                    qa=slice(qt*self.st,(qt+1)*self.st);q=qt*self.st
                    if not np.isfinite(freq[q]):continue
                    qf=int(np.floor((freq[q]-origin)/self.sf+.5))
                    if not 0<=qf<fc:continue
                    for li,lag in enumerate(self.lags):
                        st=qt+lag
                        if not 0<=st<tc:continue
                        reasons['candidate']+=1;sa=slice(st*self.st,(st+1)*self.st);s=st*self.st
                        if not active[qa].all() or not active[sa].all():reasons['mixed_or_inactive']+=1;continue
                        if unknown[qa].any() or unknown[sa].any() or boundary[qa].any() or boundary[sa].any():
                            reasons['unknown_or_boundary']+=1;continue
                        if not np.isfinite(freq[s]):reasons['outside_search']+=1;continue
                        sfreq=int(np.floor((freq[s]-origin)/self.sf))
                        if not 0<=sfreq<fc or not valid[qa,qf*self.sf:(qf+1)*self.sf].all() or not valid[sa,sfreq*self.sf:(sfreq+1)*self.sf].all():
                            reasons['invalid_mask']+=1;continue
                        anchor=origin+qf*self.sf
                        displacement=(freq[s]-anchor)/self.sf
                        if displacement<offsets[0] or displacement>offsets[-1]:reasons['outside_search']+=1;continue
                        weights=np.maximum(0.,1.-np.abs(offsets-displacement));weights*=((qf+offsets>=0)&(qf+offsets<fc))
                        if weights.sum()<=0:reasons['outside_search']+=1;continue
                        legal=set(np.flatnonzero((qf+offsets>=0)&(qf+offsets<fc)).tolist())
                        source_support=set()
                        for fs in freq[sa]:
                            source_support.update(np.flatnonzero(np.abs(offsets-(fs-anchor)/self.sf)<1.).tolist())
                        source_support &= legal
                        query_conflict=source_conflict=False
                        for oi,(other,other_active,other_unknown,other_boundary) in enumerate(rows):
                            if oi==owner:continue
                            qcells=np.floor((other[qa]-origin)/self.sf+.5).astype(np.int64)
                            if np.any((other_active[qa]|other_unknown[qa]|other_boundary[qa])&(qcells==qf)):
                                query_conflict=True;break
                            for t in range(st*self.st,(st+1)*self.st):
                                if not (other_active[t] or other_unknown[t] or other_boundary[t]):continue
                                neighbor_support=set(np.flatnonzero(np.abs(offsets-(other[t]-anchor)/self.sf)<1.).tolist())
                                if source_support&neighbor_support&legal:source_conflict=True;break
                            if source_conflict:break
                        if query_conflict:reasons['query_conflict']+=1;continue
                        if source_conflict:reasons['source_conflict']+=1;continue
                        if mask[bi,li,qt,qf]:
                            mask[bi,li,qt,qf]=False;labels[bi,li,:,qt,qf]=0.;reasons['query_conflict']+=1;continue
                        labels[bi,li,:,qt,qf]=(weights/weights.sum()).astype(np.float32)
                        mask[bi,li,qt,qf]=True;reasons['positive']+=1
        reasons['positive']=int(mask.sum())
        return labels,mask,reasons

    def __call__(self,probabilities,metadata):
        labels,mask,reasons=self.targets(metadata,tuple(probabilities.shape))
        target=torch.as_tensor(labels,device=probabilities.device,dtype=torch.float32)
        valid=torch.as_tensor(mask,device=probabilities.device)
        per=-(target*probabilities.float().clamp_min(1e-8).log()).sum(dim=2)
        loss=per[valid].mean() if mask.any() else probabilities.sum()*0.
        logs={'loss_offset_positive':loss.detach(),
              **{f'offset/{k}':probabilities.new_tensor(float(v)) for k,v in reasons.items()}}
        return loss,logs
