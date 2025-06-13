import hydra
from omegaconf import OmegaConf, DictConfig

from src.utils import parse_sum, parse_path

OmegaConf.register_new_resolver('path', parse_path)
OmegaConf.register_new_resolver('sum', parse_sum)

@hydra.main(config_path='config', config_name='extract_v3', version_base='1.1')
def extract(cfg: DictConfig):
    from src.extract_v3 import extract
    extract(cfg)

if __name__ == '__main__':
    extract()
