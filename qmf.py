import hydra
from rich import print
from omegaconf import DictConfig

from src.backend.calibration import *


@hydra.main(config_path='config', config_name='qmf', version_base='1.1')
def qmf(cfg: DictConfig):
    from src.qmf import qmf_pipeline
    if cfg.verbose:
        print(cfg)
    qmf_pipeline(**cfg.args)

if __name__ == '__main__':
    qmf()