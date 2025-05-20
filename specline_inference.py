import hydra
from omegaconf import OmegaConf, DictConfig

from src.utils import parse_sum, parse_path

OmegaConf.register_new_resolver('path', parse_path)
OmegaConf.register_new_resolver('sum', parse_sum)

@hydra.main(config_path='config', config_name='specline_inference', version_base='1.1')
def predict(cfg: DictConfig):
    from src.specline_inference import predict
    predict(cfg)

if __name__ == '__main__':
    predict()
