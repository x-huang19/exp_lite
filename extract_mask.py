import logging

import hydra
from omegaconf import OmegaConf, DictConfig

from src.utils import parse_sum, parse_path

logging.getLogger('torch').setLevel(logging.CRITICAL)
logging.getLogger('numexpr').setLevel(logging.CRITICAL)

OmegaConf.register_new_resolver('path', parse_path)
OmegaConf.register_new_resolver('sum', parse_sum)

@hydra.main(config_path='config', config_name='extract', version_base='1.1')
def extract(cfg: DictConfig):
    from src.extract import extract_mask
    extract_mask(cfg)

if __name__ == '__main__':
    extract()
