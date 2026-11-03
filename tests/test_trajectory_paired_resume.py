import copy
import pytest
import torch
from scripts.trajectory_paired_resume import normalize_completed_epoch_progress, install_vectorized_ota


def checkpoint():
    p=lambda n:{'current':{'ready':n,'completed':n},'total':{'ready':n,'completed':n}}
    batch={'current':{k:1350 for k in ('ready','started','processed','completed')},
           'total':{k:36450 for k in ('ready','started','processed','completed')},'is_last_batch':True}
    epoch={k:{'ready':27,'started':27,'processed':27,'completed':26} for k in ('current','total')}
    return {'epoch':26,'global_step':36450,'state_dict':{'model':'unchanged'},'optimizer_states':[{'x':1}],
            'lr_schedulers':[{'last_epoch':27}],'MixedPrecisionPlugin':{'scale':2},'readout_rng_state':{'python':'rng'},
            'loops':{'fit_loop':{'epoch_progress':epoch,'epoch_loop.batch_progress':batch,
             'epoch_loop.scheduler_progress':{'current':{'ready':1,'completed':1},'total':{'ready':27,'completed':27}},
             'epoch_loop.val_loop.batch_progress':p(150),'epoch_loop.automatic_optimization.optim_progress':
             {'optimizer':{'step':p(1350),'zero_grad':p(1350)}},'epoch_loop.manual_optimization.optim_step_progress':p(0)}}}


def test_completed_checkpoint_only_normalizes_loop_cursors():
    c=checkpoint();before=copy.deepcopy(c);normalize_completed_epoch_progress(c)
    fit=c['loops']['fit_loop'];assert fit['epoch_progress']['current']['completed']==27
    assert fit['epoch_loop.batch_progress']['current']['completed']==0
    assert not fit['epoch_loop.batch_progress']['is_last_batch']
    assert fit['epoch_loop.batch_progress']['total']==before['loops']['fit_loop']['epoch_loop.batch_progress']['total']
    for key in ('state_dict','optimizer_states','lr_schedulers','MixedPrecisionPlugin','readout_rng_state','global_step'):
        assert c[key]==before[key]


def test_partial_epoch_is_rejected():
    c=checkpoint();c['loops']['fit_loop']['epoch_loop.batch_progress']['current']['completed']=1349
    with pytest.raises(AssertionError):normalize_completed_epoch_progress(c)


def test_later_completed_epoch_can_be_resumed_too():
    c=checkpoint();c['epoch']=28;c['global_step']=39150
    fit=c['loops']['fit_loop']
    for tracker in fit['epoch_progress'].values():tracker.update(ready=29,started=29,processed=29,completed=28)
    fit['epoch_loop.scheduler_progress']['total']['completed']=29
    normalize_completed_epoch_progress(c)
    assert fit['epoch_progress']['current']['completed']==29


def test_vectorized_ota_matches_existing_formula(monkeypatch):
    import src.model.FLDNet as fld
    old=fld.OTA_smooth
    monkeypatch.setattr(fld,'OTA_smooth',old)
    install_vectorized_ota()
    torch.manual_seed(42)
    for x in (torch.rand(2,7,5),torch.zeros(2,7,5),torch.ones(2,7,5),-torch.ones(2,7,5)):
        assert torch.equal(old(x),fld.OTA_smooth(x))
