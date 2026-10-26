import torch
from hydra import compose, initialize_config_dir
from pathlib import Path
from hydra.utils import instantiate
from src.model.CAUNet import CAUNet
from src.module.blocks.cau_net import TemporalContinuityModule
from src.train import _uses_new_bi_eg_curriculum
from scripts.trajlg_formal_launch import build_overrides
from src.experiments.run_artifacts import resolve_run_config


def test_paper_cau_common_config_forward_backward_and_grid():
    torch.set_num_threads(2)
    run = resolve_run_config('CAU','V4_MAINLINE',42)
    overrides = build_overrides(run,42,0)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1]/'config'),version_base=None):
        cfg = compose(config_name='train_v4_cau',overrides=overrides)
    assert _uses_new_bi_eg_curriculum(cfg) and cfg.trainer.max_epochs == 27
    assert cfg.data.dataset.len_each_epoch == 5400
    model = CAUNet(instantiate(cfg.model))
    modules = [m for m in model.modules() if isinstance(m,TemporalContinuityModule)]
    assert len(modules) == 7
    assert [(b.kernel_size,b.dilation) for b in modules[0].branches] == [
        ((7,1),(1,1)),((9,1),(2,1)),((11,1),(4,1)),((1,5),(1,1))]
    x = torch.rand(1,1,256,256)
    label = torch.zeros_like(x);label[...,128] = 1
    output = model(x)
    assert output['seg'].shape == label.shape
    loss = model._loss(output['seg'],label,torch.ones_like(label))
    loss.backward()
    assert torch.isfinite(loss)
    for module in modules:
        assert module.gate.weight.grad is not None and torch.isfinite(module.gate.weight.grad).all()
        for branch in module.branches:
            assert branch.weight.grad is not None and torch.isfinite(branch.weight.grad).all()
