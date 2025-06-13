from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import DynamicDinoHead, DynamicDinoHeadConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.module.decoder_conv1d import Decoder1dModule, Decoder1dModuleConfig
from src.module.mask import block_masking
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig
from src.utils import get_rank


@dataclass
class EcapaTdnnDDinoDecModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    DynamicDinoHeadConfig,
    DinoLossConfig,
    Decoder1dModuleConfig
):
    momentum_teacher: float = 0.995
    momentum_teacher_final: float = 0.999
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    manual_optim: bool = False
    reset_step: bool = False
    mask_ratio: float = 0.
    mask_value: float = 0.
    mask_sizeh: int = 4
    mask_sizew: int = 4
    use_local: bool = False
    denoise: bool = False
    lambda_dino: float = 0.5
    lambda_recon: float = 0.5
    lambda_denoise: float = 0.5
    lambda_local: float = 0.5
    train_dino: bool = False
    train_multi: bool = False
    freeze_blocks: bool = False
    freeze_blocks_steps: int = 1000
    load_student: bool = False
    recon_layer: int = -1

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnDDinoDecModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DynamicDinoHead(cfg) if cfg.train_dino else None
        self.decoder = Decoder1dModule(cfg)
        self.mask_ratio = cfg.mask_ratio
        self.mask_value = cfg.mask_value
        self.mask_sizeh = cfg.mask_sizeh
        self.mask_sizew = cfg.mask_sizew
        self.recon_layer = cfg.recon_layer
        if not cfg.train_dino:
            self.encoder.backbone.fc = None
            self.encoder.backbone.asp = None
            self.encoder.backbone.asp_bn = None
            self.encoder.backbone.mfa = None
        elif not cfg.train_multi:
            self.decoder = None
    
    def forward(self, x, step=-1, domask=False):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
        if domask:
            x, mask = block_masking(spec, self.mask_ratio, self.mask_value, self.mask_sizeh, self.mask_sizew)
        else:
            x, mask = spec, None
        x, xl = self.encoder.forward_v1(x.transpose(1, 2))
        x, tar_idx, tar_weight = self.head(x, step)
        x_recon = self.decoder(xl[self.recon_layer]) if domask else None
        return x, tar_idx, tar_weight, spec, x_recon, mask

    def forward_mae(self, x, x_ori=None):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
            spec_ori = self.feature(x_ori) if x_ori is not None else None
        x, mask = block_masking(spec, self.mask_ratio, self.mask_value, self.mask_sizeh, self.mask_sizew)
        xl = self.encoder.forward_v2(x.transpose(1, 2))
        x_rec = self.decoder(xl[self.recon_layer])
        return spec, spec_ori, x_rec, mask
    
    def forward_dino(self, x, step=-1, domask=False):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
        if domask:
            x, mask = block_masking(spec, self.mask_ratio, self.mask_value, self.mask_sizeh, self.mask_sizew)
        else:
            x, mask = spec, None
        x = self.encoder(x.transpose(1, 2))
        x, tar_idx, tar_weight = self.head(x, step)
        return x, tar_idx, tar_weight

    def extract_feature(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
        return spec

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

    def extract_masked_embedding(self, x: Tensor, ratio: float):
        x = self.feature(x)
        x, _ = block_masking(x, ratio, 0, 4, 4)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

    def extract_mae_embedding(self, x: Tensor):
        x = self.feature(x)
        x = self.encoder.forward_v2(x.transpose(1, 2))
        embedding = x[self.recon_layer].mean(2)
        return embedding

    def extract_bottleneck(self, x: Tensor):
        embedding = self.extract_embedding(x)
        bottleneck = self.head.mlp(embedding)
        bottleneck = F.normalize(bottleneck, dim=-1, p=2)
        return bottleneck
    
    def predict(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        prediction, _, _ = self.head(embedding, -1)
        return prediction
    
    def extract_embedding_and_predict(self, x: Tensor):
        embedding = self.extract_embedding(x)
        prediction, _, _ = self.head(embedding, -1)
        return embedding, prediction
    
    def extract_bottleneck_and_predict(self, x: Tensor):
        bottleneck = self.extract_bottleneck(x)
        prediction = self.head.last_layer(bottleneck)
        return bottleneck, prediction

class EcapaTdnnDDinoDecModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnDDinoDecModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg) if cfg.train_dino else None
        self.dino = DinoLoss(cfg) if cfg.train_dino else None
        self.skip = True if cfg.momentum_teacher == 1 else False
        self.loaded = False
        self.drop_invalid = cfg.dino_head_drop_invalid
        self.valid_list = cfg.dino_head_valid_list
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, cfg.momentum_teacher_final, cfg.max_steps+1,)

        self.freeze_last_layer_steps = cfg.freeze_last_layer_steps
        self.manual_optim = cfg.manual_optim
        self.step: Tensor
        self.register_buffer('step', torch.zeros(1, dtype=torch.int))
        self.use_local = cfg.use_local
        self.denoise = cfg.denoise
        self.lambda_dino = cfg.lambda_dino
        self.lambda_recon = cfg.lambda_recon
        self.lambda_denoise = cfg.lambda_denoise
        self.lambda_local = cfg.lambda_local
        self.train_dino = cfg.train_dino
        self.train_multi = cfg.train_multi
        self.freeze_blocks = cfg.freeze_blocks
        self.freeze_blocks_step = cfg.freeze_blocks_steps

    def on_train_start(self):
        if not self.loaded and self.train_dino:
            self.teacher.load_state_dict(self.student.state_dict())
        if self.train_dino:
            self.teacher.requires_grad_(False)
        if self.freeze_blocks:
            self.student.encoder.backbone.blocks.requires_grad_(False)
    
    def on_after_backward(self, step) -> None:
        self.step += 1
        if step < self.freeze_last_layer_steps and self.train_dino:
            for n, p in self.student.named_parameters():
                if "last_layer" in n:
                    p.grad = None
        if self.freeze_blocks:
            if step > self.freeze_blocks_step:
                self.student.encoder.backbone.blocks.requires_grad_(True)
    
    def on_train_batch_end(self, *args, **kwargs):
        if self.skip and get_rank() == 0:
            pass
        elif self.train_dino:
            self.update_teacher(self.step)

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)
    
    def recon_loss(self, spec, recon, mask, spec_ori):
        lr = torch.mean((spec[mask] - recon[mask]) ** 2)
        if spec_ori is not None:
            mask_rev = ~mask
            ld = torch.mean((spec_ori[mask_rev] - recon[mask_rev]) ** 2)
        else:
            ld = 0
        return lr, ld

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None,
            global_ori: Tensor = None, local_ori: Tensor = None):
        if not self.train_dino:
            if not self.denoise:
                global_ori, local_ori = None, None
            spec_g, spec_ori_g, spec_rec_g, mask_g = self.student.forward_mae(global_x, global_ori)
            loss_rec_g, loss_den_g = self.recon_loss(spec_g, spec_rec_g, mask_g, spec_ori_g)
            loss_global = self.lambda_recon * loss_rec_g + self.lambda_denoise * loss_den_g
            if self.use_local:
                spec_l, spec_ori_l, spec_rec_l, mask_l = self.student.forward_mae(global_x, global_ori)
                loss_rec_l, loss_den_l = self.recon_loss(spec_l, spec_rec_l, mask_l, spec_ori_l)
                loss_local = self.lambda_recon * loss_rec_l + self.lambda_denoise * loss_den_l 
            else:
                loss_local = 0
            loss = (1 - self.lambda_local) * loss_global + self.lambda_local * loss_local
            loss_log = {
                'recon_global': loss_rec_g,
                'recon_local': loss_rec_l,
                'denoise_global': loss_den_g,
                'denoise_local': loss_den_l
            }
            return loss, loss_log 
        elif self.train_multi:
            assert local_x is not None
            assert step is not None
            # compute teacher
            with torch.no_grad():
                teacher_global, tar_idx, tar_weight, _, _, _ = self.teacher(global_x, step)
                if self.denoise:
                    spec_ori_g = self.teacher.extract_feature(global_ori)
                    spec_ori_l = self.teacher.extract_feature(local_ori)
                else:
                    spec_ori_g, spec_ori_l = None, None
            # compute student
            student_global, _, _, spec_g, spec_rec_g, mask_g = self.student(global_x, -1, True)
            student_local, _, _, spec_l, spec_rec_l, mask_l = self.student(local_x, -1, self.use_local)
            student_out = torch.cat([student_global, student_local])

            loss_rec_g, loss_den_g = self.recon_loss(spec_g, spec_rec_g, mask_g, spec_ori_g)
            loss_rec_l, loss_den_l = self.recon_loss(spec_l, spec_rec_l, mask_l, spec_ori_l) if self.use_local else 0
            loss_dino = self.dino(student_out, teacher_global, step)
            loss = self.lambda_dino * loss_dino + (1 - self.lambda_dino) * (
                self.lambda_recon * (loss_rec_g + self.lambda_local * loss_rec_l) + 
                self.lambda_denoise * (loss_den_g + self.lambda_local * loss_den_l)
            )
            loss_log = {
                'dino': loss_dino,
                'recon_global': loss_rec_g,
                'recon_local': loss_rec_l,
                'denoise_global': loss_den_g,
                'denoise_local': loss_den_l
            }
            if tar_idx is not None:
                self.teacher.head.update_weight(tar_idx, tar_weight)
                self.student.head.update_weight(tar_idx, tar_weight)
            return loss, loss_log
        else:
            assert local_x is not None
            assert step is not None
            # compute global
            student_global, _, _ = self.student.forward_dino(global_x, -1)
            with torch.no_grad():
                teacher_global, tar_idx, tar_weight = self.teacher.forward_dino(global_x, step)
            # compute local
            student_local, _, _ = self.student.forward_dino(local_x, -1)
            student_out = torch.cat([student_global, student_local])
            loss = self.dino(student_out, teacher_global, step)
            if tar_idx is not None:
                self.teacher.head.update_weight(tar_idx, tar_weight)
                self.student.head.update_weight(tar_idx, tar_weight)
            return loss

    def extract_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_embedding(x)
        elif mode == 'student':
            embedding = self.student.extract_embedding(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    def extract_masked_embedding(self, x: Tensor, mode: str = 'teacher', ratio: float = 0.3):
        if mode == 'teacher':
            embedding = self.teacher.extract_masked_embedding(x, ratio)
        elif mode == 'student':
            embedding = self.student.extract_masked_embedding(x, ratio)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    def extract_mae_embedding(self, x: Tensor):
        embedding = self.student.extract_mae_embedding(x)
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
        cfg: EcapaTdnnDDinoDecModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnDDinoDecModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'dino' in checkpoint:
                # if model.student.head.last_layer.weight.shape != cfg.dino_head_hidden_dim:
                if cfg.reset_step:
                    sd['step'] = torch.zeros(1, dtype=torch.long)
                keys = model.load_state_dict(sd, strict=False)
                if not cfg.load_student:
                    model.loaded = True
                print(f'teacher loading option: {model.loaded}')
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'EcapaTdnnDDinoModel load checkpoint {checkpoint} with {keys}')
        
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