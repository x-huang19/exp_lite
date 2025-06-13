import sys
import torch
from thop import profile
from omegaconf import OmegaConf
from src.build import build_model

flops_cuda = lambda model, spec: profile(model.cuda(), inputs=(spec.cuda(), ), verbose=False)

def train(path_cfg):
    print(path_cfg)
    cfg = OmegaConf.load(path_cfg)
    model = build_model(cfg).eval()
    x = torch.randn(1, 200, 80)
    macs, params = flops_cuda(model.encoder, x)
    print(macs, params)

if __name__ == '__main__':
    train(sys.argv[1])