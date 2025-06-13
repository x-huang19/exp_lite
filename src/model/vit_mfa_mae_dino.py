from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print, get_rank
from hydra.utils import instantiate
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import DinoHead, DinoHeadConfig
from src.module.vit_mfa_mae import VitMfaMaeModule, VitMfaMaeModuleConfig
from src.optim.loss.mae_loss import MaeLoss, MaeLossConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig


@dataclass
class VitMfaMaeDinoModelConfig(
    MelSpecModuleConfig,
    VitMfaMaeModuleConfig,
    DinoHeadConfig,
    DinoLossConfig,
    MaeLossConfig
):
    momentum_teacher: float = 0.995
    momentum_teacher_final: float = 0.999
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    manual_optim: bool = False
    mae_loss_weight: float = 0.5
    reset_step: bool = False
    grad_accu: int = 1

class Backbone(nn.Module):
    def __init__(
        self,
        cfg: VitMfaMaeDinoModelConfig
    ) -> None:
        super().__init__()
        # assert cfg.conformer_version == 2
        self.feature = MelSpecModule(cfg)
        self.encoder = VitMfaMaeModule(cfg)
        self.head = DinoHead(cfg)
    
    def forward(self, x: Tensor, mask_ratio=1.0):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x_spec = x.transpose(1, 2)
        x_embd, x_recon, mask = self.encoder(x.unsqueeze(1), mask_ratio)
        x = self.head(x_embd)
        return x, x_spec, x_recon, mask
    
    def forward_dino(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding_mfa = self.encoder.forward_embedding(x.unsqueeze(1))
        x = self.head(embedding_mfa)
        return x

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder.forward_embedding(x.unsqueeze(1))
        return embedding

    def extract_bottleneck(self, x: Tensor):
        embedding = self.extract_embedding(x)
        bottleneck = self.head.mlp(embedding)
        bottleneck = F.normalize(bottleneck, dim=-1, p=2)
        return bottleneck
    
    def predict(self, x: Tensor):
        embedding = self.extract_embedding(x)
        prediction = self.head(embedding)
        return prediction
    
    def extract_embedding_and_predict(self, x: Tensor):
        embedding = self.extract_embedding(x)
        prediction = self.head(embedding)
        return embedding, prediction
    
    def extract_bottleneck_and_predict(self, x: Tensor):
        bottleneck = self.extract_bottleneck(x)
        prediction = self.head.last_layer(bottleneck)
        return bottleneck, prediction

class VitMfaMaeDinoModel(LightningModule):
    def __init__(
        self,
        cfg: VitMfaMaeDinoModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = Backbone(cfg)
        self.teacher = Backbone(cfg)
        self.dino = DinoLoss(cfg)
        self.mae = MaeLoss(cfg)
        self.skip = True if cfg.momentum_teacher == 1 else False
        self.loaded = False
        self.valid_list = cfg.dino_head_valid_list
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, cfg.momentum_teacher_final, cfg.max_steps+1,)
        self.dino_loss_weight = 1 - cfg.mae_loss_weight
        self.mae_loss_weight = cfg.mae_loss_weight

        self.freeze_last_layer_steps = cfg.freeze_last_layer_steps
        self.manual_optim = cfg.manual_optim
        # self.step = 0
        self.register_buffer('step', torch.tensor(0))
        self.grad_accu = cfg.grad_accu
        self.reset_step = cfg.reset_step

    def on_train_start(self):
        if not self.loaded:
            self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
        
    def on_after_backward(self, step):
        self.step += 1
        if step < self.freeze_last_layer_steps:
            for n, p in self.student.named_parameters():
                if "last_layer" in n:
                    p.grad = None

    def on_train_batch_end(self, *args, **kwargs):
        if self.skip and get_rank() == 0:
            pass
        else:
            self.update_teacher(self.step)

    def update_teacher(self, step):
        if step % self.grad_accu != 0:
            return
        m = self.teacher_momentum[step.item() // self.grad_accu]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None):
        assert local_x is not None
        assert step is not None
        # compute global
        student_global, student_spec, student_recon, student_mask = self.student(global_x, 1.0)
        with torch.no_grad():
            teacher_global = self.teacher.forward_dino(global_x)
        # compute local
        student_local = self.student.forward_dino(local_x)
        student_out = torch.cat([student_global, student_local])

        dino_loss = self.dino(student_out, teacher_global, step)
        mae_loss = self.mae(student_spec, student_recon, student_mask)
        loss = self.dino_loss_weight * dino_loss + self.mae_loss_weight * mae_loss
        self.log_dict({'dino': dino_loss, 'mae': mae_loss}, on_step=True, on_epoch=False)
        return loss

    def extract_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_embedding(x)
        elif mode == 'student':
            embedding = self.student.extract_embedding(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    def extract_bottleneck(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_bottleneck(x)
        elif mode == 'student':
            embedding = self.student.extract_bottleneck(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    def predict(self, x: Tensor, mode: str = 'teacher'):
        backbone = getattr(self, mode)
        prediction = backbone.predict(x)
        return prediction
    
    def extract_embedding_and_predict(self, x: Tensor, mode: str = 'teacher'):
        backbone = getattr(self, mode)
        embedding, prediction = backbone.extract_embedding_and_predict(x)
        return embedding, prediction

    def extract_bottleneck_and_predict(self, x: Tensor, mode: str = 'teacher'):
        backbone = getattr(self, mode)
        bottleneck, prediction = backbone.extract_bottleneck_and_predict(x)
        return bottleneck, prediction

    @staticmethod
    def build(
        cfg: VitMfaMaeDinoModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = VitMfaMaeDinoModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'dino' in checkpoint:
                if ('step' not in sd) or (cfg.reset_step is True):
                    sd['step'] = torch.tensor(0)
                keys = model.load_state_dict(sd, strict=True)
                model.loaded = True
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'VitMfaMaeDinoModel load checkpoint {checkpoint} with {keys}')

        if cfg.dino_head_drop_invalid:
            model.teacher.head.load_valid()
            model.student.head.load_valid()
            model.dino.load_valid(cfg.dino_head_valid_list)
            print(f'drop invalid dims, cur dim is {model.teacher.head.last_layer.weight_v.shape}, {model.dino.center.shape}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        if self.manual_optim:
            print('only optimize student parameters')
            
            regularized = []
            not_regularized = []
            for name, param in self.student.named_parameters():
                if not param.requires_grad:
                    continue
                # we do not regularize biases nor Norm parameters
                if name.endswith(".bias") or len(param.shape) == 1:
                    not_regularized.append(param)
                else:
                    regularized.append(param)
            param_groups = [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]
            # param_groups = [
            #     {'params': (p for n, p in self.student.named_parameters()
            #                 if ('bias' not in n) and ('bn' not in n) and len(p.shape) != 1)},
            #     {'params': (p for n, p in self.student.named_parameters()
            #                 if ('bias' in n) or ('bn' in n) or (len(p.shape) == 1)),
            #         'weight_decay': 0}
            # ]
            optimizer = instantiate(cfg.optim.algo, params=param_groups)
        else:
            optimizer = instantiate(cfg.optim.algo, params=self.parameters())
        scheduler = {
                "scheduler": instantiate(cfg.optim.schedule.scheduler, optimizer=optimizer),
                "monitor": cfg.optim.schedule.monitor,
                "interval": cfg.optim.schedule.interval,
                "frequency": cfg.optim.schedule.frequency,
                "name": cfg.optim.schedule.name,
            }
        scheduler = {k: v for k, v in scheduler.items() if v is not None}
        if cfg.load_optim and cfg.checkpoint is not None:
            ckpt = torch.load(cfg.checkpoint, map_location='cpu')
            k1 = optimizer.load_state_dict(ckpt['optimizer_states'][0])
            k2 = scheduler['scheduler'].load_state_dict(ckpt['lr_schedulers'][0])
            print(f'load optimizer checkpoint: {k1}')
            print(f'load scheduler checkpoint: {k2}')

        return optimizer, scheduler