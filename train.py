import logging

import hydra
from src.utils import print
from omegaconf import OmegaConf, DictConfig

from src.utils import parse_axb, parse_sum, parse_path

logging.getLogger('torch').setLevel(logging.CRITICAL)
logging.getLogger('numexpr').setLevel(logging.CRITICAL)

OmegaConf.register_new_resolver('path', parse_path)
OmegaConf.register_new_resolver('sum', parse_sum)
OmegaConf.register_new_resolver('axb', parse_axb)

@hydra.main(config_path='config', config_name='train', version_base='1.1')
def train(cfg: DictConfig):
    from src.train import train
    train(cfg)

if __name__ == '__main__':
    train()
