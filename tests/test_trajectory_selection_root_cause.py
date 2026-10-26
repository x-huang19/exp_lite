import torch
from scripts.trajectory_selection_root_cause import margin_parts, centered_offset_logits


def test_affine_margin_decomposition_and_spatial_mean_separation():
    w=torch.tensor([[1.,2.],[-1.,.5]])
    bias=torch.tensor([.2,-.3]);local=torch.tensor([2.,1.]);mean=torch.tensor([.3,.4])
    result=margin_parts(w,bias,local,mean,0,1)
    expected=(w@local+bias)[0]-(w@local+bias)[1]
    assert abs(result['total']-float(expected))<1e-6
    assert abs(result['bias']+result['mean_feature']+result['local_deviation']-result['total'])<1e-6
    changed=margin_parts(w,bias,local,mean+1,0,1)
    assert changed['total']==result['total']
    assert changed['mean_feature']!=result['mean_feature']


def test_centered_candidate_removes_common_response_retains_bias_and_local_variation():
    bias=torch.tensor([.1,.2,-.1])[None,:,None,None]
    local=torch.tensor([[-1.,1.],[-2.,2.]])[None,None].expand(1,3,2,2)
    common=torch.tensor([8.,-3.,4.])[None,:,None,None]
    logits=common+bias+local
    corrected=centered_offset_logits(logits,bias)
    assert torch.allclose(corrected,bias+local,atol=1e-6)
    assert torch.allclose(centered_offset_logits(common.expand_as(logits)+bias,bias),bias.expand_as(logits),atol=1e-6)
