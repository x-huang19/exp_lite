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
from src.module.decoder_rnn import DecRnnModule, DecRnnModuleConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig
from src.utils import get_rank


@dataclass
class EcapaTdnnDDinoDecRnnModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    DynamicDinoHeadConfig,
    DinoLossConfig,
    DecRnnModuleConfig
):
    momentum_teacher: float = 0.995
    momentum_teacher_final: float = 0.999
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    manual_optim: bool = False
    reset_step: bool = False
    use_local: bool = False
    lambda_dino: float = 0.5
    lambda_local: float = 0.5
    lambda_consist: float = 0.5
    train_dino: bool = False
    train_multi: bool = False
    freeze_blocks: bool = False
    freeze_blocks_steps: int = 1000
    load_student: bool = False

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnDDinoDecRnnModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DynamicDinoHead(cfg) if cfg.train_dino else None
        self.decoder = DecRnnModule(cfg)
        if not cfg.train_dino:
            self.encoder.backbone.fc = None
            self.encoder.backbone.asp = None
            self.encoder.backbone.asp_bn = None
            self.encoder.backbone.mfa = None
        elif not cfg.train_multi:
            self.decoder = None
    
    def forward(self, x, step=-1):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
        x, xl = self.encoder.forward_v1(spec.transpose(1, 2))
        x, tar_idx, tar_weight = self.head(x, step)
        x_recon = self.decoder(xl[-1])
        return x, tar_idx, tar_weight, x_recon

    def forward_denoise(self, x, x_ori=None):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
            spec_ori = self.feature(x_ori) if x_ori is not None else None
        xl = self.encoder.forward_v2(spec.transpose(1, 2))
        x_rec = self.decoder(xl[-1])
        return spec, spec_ori, x_rec
    
    def forward_dino(self, x, step=-1):
        with torch.cuda.amp.autocast(False):
            spec = self.feature(x)
        x = self.encoder(spec.transpose(1, 2))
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
    
    def extract_denoised_embedding(self, x: Tensor):
        x = self.feature(x)
        xl = self.encoder.forward_v2(x.transpose(1, 2))
        x_rec = self.decoder(xl[-1])
        embedding = self.encoder(x_rec.transpose(1, 2))
        return embedding

class EcapaTdnnDDinoDecRnnModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnDDinoDecRnnModelConfig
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
        self.lambda_dino = cfg.lambda_dino
        self.lambda_local = cfg.lambda_local
        self.lambda_consist = cfg.lambda_consist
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
    
    def mae_loss(self, spec_ori: Tensor, recon: Tensor):
        _, D, _ = spec_ori.shape
        loss = (spec_ori - recon).abs().mean() * D
        return loss

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None,
            global_ori: Tensor = None, local_ori: Tensor = None):
        if not self.train_dino:
            _, spec_ori_g, spec_rec_g = self.student.forward_denoise(global_x, global_ori)
            loss_denoise_g = self.mae_loss(spec_ori_g, spec_rec_g)
            
            if self.use_local:
                _, spec_ori_l, spec_rec_l = self.student.forward_denoise(global_x, global_ori)
                loss_denoise_l = self.mae_loss(spec_ori_l, spec_rec_l)
            else:
                loss_denoise_l = 0
            loss = (1 - self.lambda_local) * loss_denoise_g + self.lambda_local * loss_denoise_l
            loss_log = {
                'denoise_global': loss_denoise_g,
                'denoise_local': loss_denoise_l
            }
            return loss, loss_log 
        elif self.train_multi:
            assert local_x is not None
            assert step is not None
            # compute teacher
            with torch.no_grad():
                teacher_global, tar_idx, tar_weight, spec_rec_g_t = self.teacher(global_x, step)
                spec_ori_g = self.teacher.extract_feature(global_ori)
                spec_ori_l = self.teacher.extract_feature(local_ori)
            # compute student
            student_global, _, _, spec_rec_g = self.student(global_x, -1)
            student_local, _, _, spec_rec_l = self.student(local_x, -1)
            student_out = torch.cat([student_global, student_local])

            loss_denoise_g = self.mae_loss(spec_ori_g, spec_rec_g)
            loss_denoise_l = self.mae_loss(spec_ori_l, spec_rec_l) if self.use_local else 0
            loss_consist = self.mae_loss(spec_rec_g_t, spec_rec_g) if self.lambda_consist > 0 else 0
            loss_dino = self.dino(student_out, teacher_global, step)
            loss = self.lambda_dino * loss_dino + (1 - self.lambda_dino) * (
                (loss_denoise_g + self.lambda_local * loss_denoise_l + self.lambda_consist * loss_consist)
            )
            loss_log = {
                'dino': loss_dino,
                'denoise_global': loss_denoise_g,
                'denoise_local': loss_denoise_l,
                'consistant': loss_consist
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
    
    def extract_denoised_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_denoised_embedding(x)
        elif mode == 'student':
            embedding = self.student.extract_denoised_embedding(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    @staticmethod
    def build(
        cfg: EcapaTdnnDDinoDecRnnModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnDDinoDecRnnModel(cfg)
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