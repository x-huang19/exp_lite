from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from src.utils import print
from src.module.vit import VitModule, VitModuleConfig
from src.model.utils import cosine_scheduler
from src.module.mask import MaskModule, MaskModuleConfig
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig


@dataclass
class VitData2VecModelConfig(
    MelSpecModuleConfig,
    MaskModuleConfig,
    VitModuleConfig,
):
    momentum_teacher: int = 0.995
    max_steps: int = 10000

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: VitData2VecModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.mask = MaskModule(cfg)
        self.encoder = VitModule(cfg)
    
    def forward(self, x, do_mask = True):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x, mask = self.mask(x, do_mask=do_mask)
        x = self.encoder(x.unsqueeze_(1))
        return x, mask

    def extract_embedding(self, x):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        return embedding

class VitData2VecModel(LightningModule):
    def __init__(
        self,
        cfg: VitData2VecModelConfig
    ):
        super().__init__()

        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg)
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 0.999, cfg.max_steps+1,)
        self.msn = nn.MSELoss()

        self.step = 0

    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_after_backward(self) -> None:
        self.step += 1
    
    def on_train_batch_end(self, *args, **kwargs):
        self.update_teacher(self.step)

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    def forward(self, x: Tensor, step: int = None):
        assert step is not None
        s_out, s_mask = self.student(x)
        t_out, t_mask = self.teacher(x, do_mask=False)
        assert t_mask is None
        loss = self.msn(s_out[s_mask], t_out[s_mask])
        return loss

    def extract_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_embedding(x)
        elif mode == 'student':
            embedding = self.student.extract_embedding(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding
    
    @staticmethod
    def build(
        cfg: VitData2VecModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = VitData2VecModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'msn' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'VitData2VecModel load checkpoint {checkpoint} with {keys}')
        return model
