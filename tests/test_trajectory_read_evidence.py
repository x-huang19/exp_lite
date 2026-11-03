import torch
from src.module.blocks.trajectory_correlation import _build_valid_mask, _shift_tensor
from scripts.trajectory_coordinate_probe import fixed_frequency_logits
from scripts.trajectory_read_evidence import source_rows


def test_positive_lag_and_offset_read_future_higher_frequency():
    x=torch.arange(20).view(1,1,4,5).float()
    for dt in (1,2):
        for df in (-1,0,1):
            actual=_shift_tensor(x,dt,df)[0,0]
            valid=_build_valid_mask(4,5,dt,df,x.device)
            for t,f in valid.nonzero().tolist():
                assert actual[t,f]==x[0,0,t+dt,f+df]
            assert not valid[-dt:].any()


def test_offset_zero_mask_preserves_empty_lags_without_renormalizing_lags():
    from src.module.blocks.trajectory_aligned_mixer import TrajectoryAlignedMixer
    mixer=TrajectoryAlignedMixer(4,temporal_lags=(1,2),frequency_offsets=(-1,0,1),align_channels=2)
    value=torch.ones(1,2,4,5);logits=torch.randn(1,2,3,4,5)
    valid=torch.stack([torch.stack([_build_valid_mask(4,5,t,f,value.device) for f in (-1,0,1)]) for t in (1,2)])[None]
    lag=torch.tensor([.25,.75]).view(1,2,1,1).expand(1,2,4,5)
    out,_=mixer._soft_align(value,fixed_frequency_logits(logits,(-1,0,1)),valid,lag)
    assert torch.allclose(out[0,:,0],torch.ones(2,5))
    assert torch.allclose(out[0,:,2],torch.full((2,5),.25))
    assert torch.equal(out[0,:,3],torch.zeros(2,5))


def test_source_geometry_separates_overlap_and_time_boundary():
    def track(role,freq):
        return {'role':role,'active':[True]*256,'unknown':[False]*256,'boundary':[False]*256,
                'f_emit_hz':[freq]*256}
    meta={'line_tracks':[track('target',20.),track('background_neighbor',24.)]}
    rows=source_rows(meta,10,10)
    assert all(r['same']==[3] and r['neighbor']==[5] and not r['overlap'] for r in rows)
    meta['line_tracks'][1]['f_emit_hz']=[20.]*256
    assert all(r['overlap']==[3] for r in source_rows(meta,10,10))
    tail=source_rows(meta,62,10)
    assert [r['time_valid'] for r in tail]==[True,False,False,False]
