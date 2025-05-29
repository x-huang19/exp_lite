from omegaconf import DictConfig
from pytorch_lightning.loggers import TensorBoardLogger
from src.build import build_task, build_dataset, build_trainer
from pytorch_lightning import seed_everything

def train(cfg: DictConfig):

    if cfg.mix_train:
        seed_everything(cfg.seed, workers=True)
        dateset = build_dataset(cfg)  # 构建数据集
        task = build_task(cfg)
        trainer = build_trainer(cfg)  # 构建训练器

        trainer.fit(task,datamodule=dateset)
    
# mix dataset pretraining
    else:
##### mix simalute training #####
        trainer = build_trainer(cfg)
        task = build_task(cfg)
        for dataset_config in cfg.datasets:
            print(f"Training with dataset: {dataset_config.name}")
            
            # 更新数据集配置到主配置文件中
            cfg.data.dataset.name = dataset_config.name
            cfg.data.dataset.ground_truths = dataset_config.ground_truths
            # print(cfg.data.dataset)
            cfg.trainer.max_epochs = dataset_config.max_epochs
            dataset = build_dataset(cfg)
            # resume: need checkpoint and continue training model
            
            trainer.fit(task, datamodule=dataset)
