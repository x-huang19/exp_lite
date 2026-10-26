from importlib import import_module
import os

import torch
import torch.nn as nn
from omegaconf import DictConfig
from hydra.utils import instantiate
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from src.utils import dino_get_params_groups
from src.utils import rich_print as print
from src.task.ssl import SslTask
from src.task.base import BaseTask
from src.task.classification import ClassificationTask
from src.task.Rebuild import RebuildTask
from src.task.LineSpecDetec import LineSpecDetecTask
from src.task.ssl_line_detection import SslSpTask
from src.callbacks.freq_line_curriculum import FreqLineCurriculumCallback
from src.callbacks.freq_line_checkpoint import FreqLineModelCheckpoint
from src.callbacks.new_simulation_curriculum import NewSimulationCurriculumCallback
# from pytorch_lightning.strategies import DDPStrategy, DataParallelStrategy
from pytorch_lightning.strategies import DDPStrategy

def build_pipeline(cfg: DictConfig):
    # load data pipelines
    if cfg.data.pipeline.get("augmentations", None) is not None:
        print(cfg.data.pipeline.get("augmentations"))
        augment_wrappers = [
            instantiate(cfg.data.pipeline[n])
            for n in cfg.data.pipeline.get("augmentations")
        ]
    else:
        augment_wrappers = None

    pipeline = [
        instantiate(cfg.data.pipeline[n])
        if (cfg.data.pipeline[n]["_target_"] != "src.data.preprocess.spec_augment.SpectralAugmenter")
        else instantiate(cfg.data.pipeline[n], augmenters=augment_wrappers)
        for n in cfg.data.pipeline.train_pipeline
    ]
    return pipeline

def build_dataset(cfg: DictConfig):

    # 根据配置文件实现动态地定义类
    package, name = cfg.data.dataset._target_.rsplit('.', maxsplit=1)
    print(f'{cfg.data.dataset._target_}')
    dataset_class = getattr(import_module(package), name[:-6])
    print(f'{dataset_class}')
    # 根据配置文件中指定的config类路径构建相应的config对象
    dataset_cfg = instantiate(cfg.data.dataset)
    dataloader_cfg = instantiate(cfg.data.dataloader)
    train_pipeline = build_pipeline(cfg)

    dataset = dataset_class(dataset_cfg, dataloader_cfg, train_pipeline)
    #  dataset = dataset_class(dataset_cfg, dataloader_cfg)
    dataset.setup()
    dataset.summary()
    return dataset

def build_model(cfg: DictConfig):
    package, name = cfg.model._target_.rsplit('.', maxsplit=1)
    model_class = getattr(import_module(package), name[:-6])
    print(f'{model_class}')
    model_cfg = instantiate(cfg.model)
    model = model_class.build(
        model_cfg, cfg.checkpoint, offset=cfg.spk_offset
    )
    return model

def build_optimizer(
    cfg: DictConfig, 
    model: nn.Module
):
    if hasattr(model, 'build_optimizer'):
        return model.build_optimizer(cfg)
    else:
        # if hasattr(model, 'teacher') and hasattr(model, 'student'):
        #     parameters = dino_get_params_groups(model.student)
        #     optimizer = instantiate(cfg.optim.algo, params=parameters)
        #     print('model with ema module only optimize student module')
        # else:
        optimizer = instantiate(cfg.optim.algo, params=model.parameters())
        scheduler = {
                "scheduler": instantiate(cfg.optim.schedule.scheduler, optimizer=optimizer),
                "monitor": cfg.optim.schedule.monitor,
                "interval": cfg.optim.schedule.interval,
                "frequency": cfg.optim.schedule.frequency,
                "name": cfg.optim.schedule.name,
            }
            # remove None values from dict
        scheduler = {k: v for k, v in scheduler.items() if v is not None}
        if cfg.load_optim and cfg.checkpoint is not None:
            ckpt = torch.load(cfg.checkpoint, map_location='cpu')
            k1 = optimizer.load_state_dict(ckpt['optimizer_states'][0])
            k2 = scheduler['scheduler'].load_state_dict(ckpt['lr_schedulers'][0])
            print(f'load optimizer checkpoint: {k1}')
            print(f'load scheduler checkpoint: {k2}')

        return optimizer, scheduler

def build_callback(cfg: DictConfig):
    cbs = []
    for key in cfg.callback:
        cbs.append(instantiate(cfg.callback[key]))
    return cbs

def build_task(cfg: DictConfig) -> BaseTask:

    model = build_model(cfg)
    optimizer, scheduler = build_optimizer(cfg, model)
    print(scheduler)
    if cfg.task == 'classification':
        task = ClassificationTask(cfg, model, optimizer, scheduler)
    elif cfg.task == 'Rebuild':
        task = RebuildTask(cfg, model, optimizer, scheduler)
    elif cfg.task == 'LineSpecDetec':
        task = LineSpecDetecTask(cfg, model, optimizer, scheduler)
    elif cfg.task =='ssl_line_detection':
        task = SslSpTask(cfg, model, optimizer, scheduler)
    else:
        raise ValueError(f'invalid task: {cfg.task}')
    return task

def build_trainer(cfg:DictConfig) -> Trainer:
    callbacks = build_callback(cfg)
    model_target = str(cfg.model.get("_target_", ""))
    is_bi_eg_model = any(
        name in model_target
        for name in (
            "BiEGPGLGNetLite",
            "BiEGTrajLGNet",
            "CAUNet",
        )
    )

    if (
        bool(cfg.get("new_data_root", ""))
        and is_bi_eg_model
    ):
        callbacks.append(NewSimulationCurriculumCallback())

    if is_bi_eg_model:
        # The BiEG checkpoint set below replaces the generic checkpoint
        # callback. Keeping both creates duplicate state keys in Lightning.
        callbacks = [callback for callback in callbacks if not isinstance(callback, ModelCheckpoint)]
        robust_enabled = bool(cfg.data.dataset.get("robust_validation", False))
        monitors = [("anchor", "val_anchor_f1")]
        if robust_enabled:
            monitors.extend([("robust", "val_robust_f1"), ("combined", "val_combined_score")])
        for role, monitor in monitors:
            callbacks.append(
                ModelCheckpoint(
                    monitor=monitor,
                    mode="max",
                    save_top_k=1,
                    save_last=False,
                    filename=f"best_{role}-{{epoch:03d}}-{{{monitor}:.4f}}",
                )
            )
        callbacks.append(
            ModelCheckpoint(
                monitor=None,
                save_top_k=0,
                save_last=True,
                filename="last",
            )
        )

    if (
        cfg.model.get("model_name", "") == "FreqLineNetV3"
        and cfg.get("train_type", "") in ("online_ger", "offline")
    ):
        callbacks.append(FreqLineCurriculumCallback())

    if cfg.model.get("model_name", "") == "FreqLineNetV3":
        # Keep the legacy monitor for compatibility and additionally retain
        # anchor/robust/combined best checkpoints for curriculum analysis.
        for role, monitor in (
            ("anchor", "val_line_f1"),
            ("robust", "val_robust_f1"),
            ("combined", "val_combined_score"),
        ):
            checkpoint = FreqLineModelCheckpoint(
                monitor=monitor,
                mode="max",
                save_top_k=1,
                save_last=False,
                filename=f"best_{role}",
                freq_line_role=role,
            )
            callbacks.append(checkpoint)

    # 单机单卡使用auto
    # if cfg.strategy == 'dp':
    #     # strategy = DataParallelStrategy()
    #     print('edited by huangxian')
    # else:
    #     strategy = DDPStrategy(find_unused_parameters=cfg.find_unused_parameters)
    
    # FreqLineNetV3 changes ``requires_grad`` at the fixed-SNR -> mixed
    # curriculum boundary (Stage1/CLGI gamma freezing).  DDP must therefore
    # discover unused parameters even if an older config still says false.
    find_unused_parameters = bool(cfg.find_unused_parameters)
    if (
        cfg.model.get("model_name", "") == "FreqLineNetV3"
        and str(cfg.get("train_type", "")) in ("online_ger", "offline")
        and bool((cfg.get("curriculum") or {}).get("enabled", True))
    ):
        find_unused_parameters = True
    ddp_backend = cfg.get("ddp_backend", None) or os.environ.get("LINE_DDP_BACKEND")
    ddp_kwargs = {"find_unused_parameters": find_unused_parameters}
    if ddp_backend:
        ddp_kwargs["process_group_backend"] = str(ddp_backend)
        print(f"DDP process group backend: {ddp_backend}")
    strategy = DDPStrategy(**ddp_kwargs)
    Trainer = instantiate(
        cfg.trainer,
        strategy=strategy,
        callbacks=callbacks)
    
    return Trainer
