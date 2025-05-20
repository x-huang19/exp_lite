from omegaconf import DictConfig
from pytorch_lightning.loggers import TensorBoardLogger
from src.build import build_task, build_dataset, build_trainer
from pytorch_lightning import seed_everything

def train(cfg: DictConfig):

    seed_everything(cfg.seed, workers=True)
    dateset = build_dataset(cfg)  # 构建数据集
    task = build_task(cfg)
    trainer = build_trainer(cfg)  # 构建训练器

    trainer.fit(task,datamodule=dateset)
    
# mix dataset pretraining

##### FLDNet mix simalute training
    # logger = TensorBoardLogger(save_dir=cfg.logdir) # 定义同一个logger 每次更换数据集在同一个logger内
    # for dataset_config in cfg.datasets:
    #     print(f"Training with dataset: {dataset_config.name}")
    #     # 更新配置以包含当前数据集的特定参数
    #     dataset_cfg = {
    #         'name': dataset_config.name,
    #         'name_val': dataset_config.name_val,
    #         'ground_truths': dataset_config.ground_truths,
    #         'ground_truths_val': dataset_config.ground_truths_val,
    #     }
        
    #     # 更新数据集配置到主配置文件中
    #     cfg.data.dataset.name = dataset_config.name
    #     cfg.data.dataset.name_val = dataset_config.name_val
    #     cfg.data.dataset.ground_truths = dataset_config.ground_truths
    #     cfg.data.dataset.ground_truths_val = dataset_config.ground_truths_val
    #     # print(cfg.data.dataset)
    #     cfg.trainer.max_epochs = dataset_config.max_epochs
    #     dataset = build_dataset(cfg)
    #     # resume: need checkpoint and continue training model
    #     trainer = build_trainer(cfg, logger)
    #     trainer.fit(task, datamodule=dataset)
