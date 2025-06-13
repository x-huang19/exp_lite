from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.conformer_mfa import (ConformerMfaModule,
                                      ConformerMfaModuleConfig)


@dataclass
class ConformerMfaMocoModelConfig(
    MelSpecModuleConfig,
    ConformerMfaModuleConfig,
):
    moco_dim: int = 256
    moco_queue: int = 4096
    moco_temp: float = 0.07
    moco_momentum: float = 0.999

class Backbone(nn.Module):
    def __init__(
        self,
        cfg: ConformerMfaMocoModelConfig
    ) -> None:
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = ConformerMfaModule(cfg)
    
    def forward(self, x):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose(1, 2))
        return x

class ConformerMfaMocoModel(LightningModule):
    def __init__(
        self,
        cfg: ConformerMfaMocoModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = Backbone(cfg)
        self.teacher = Backbone(cfg)
        self.ce = nn.CrossEntropyLoss()
        self.loaded = False
        self.momentum = cfg.moco_momentum
        self.temperature = cfg.moco_temp
        self.queue_len = cfg.moco_queue
        self.step = 0

        self.register_buffer("queue", torch.randn(cfg.moco_dim, cfg.moco_queue))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    def on_train_start(self):
        if not self.loaded:
            self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
        
    def on_after_backward(self, step):
        self.step += 1

    def on_train_batch_end(self, *args, **kwargs):
        self.update_teacher(self.step)

    def update_teacher(self, step):
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(self.momentum).add_((1 - self.momentum) * k.detach().data)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: Tensor):
        # gather keys before updating queue

        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.queue_len % batch_size == 0  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.queue_len  # move pointer

        self.queue_ptr[0] = ptr

    def forward(self, pair_a: Tensor, pair_b: Tensor = None, step: int = None):
        assert pair_b is not None
        assert step is not None

        q = self.student(pair_a)
        q = F.normalize(q, dim=1)

        with torch.no_grad():
            k = self.teacher(pair_b)
            k = F.normalize(k, dim=1)
        
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long).cuda(pair_a.device)
        loss = self.ce(logits, labels)

        self._dequeue_and_enqueue(k)
        return loss

    def extract_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher(x)
        elif mode == 'student':
            embedding = self.student(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding
    
    @staticmethod
    def build(
        cfg: ConformerMfaMocoModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ConformerMfaMocoModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'moco' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
                model.loaded = True
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'ConformerMfaMocoModel load checkpoint {checkpoint} with {keys}')
        return model
