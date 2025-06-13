from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import DinoHead, DinoHeadConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
        for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output

@dataclass
class EcapaTdnnSslSpV3ModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    DinoHeadConfig
):
    use_dino_head: bool = True
    queue_size: int = 65536
    temperature: float = 0.07
    momentum_teacher: float = 0.999
    shuffle_bn: bool = False
    norm_output: bool = False
    max_steps: int = 1000

class Backbone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnSslSpV3ModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DinoHead(cfg) if cfg.use_dino_head else nn.Identity()
    
    def forward(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose_(1, 2))
        x = self.head(x)
        return x
    
    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

class EcapaTdnnSslSpV3Model(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnSslSpV3ModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = Backbone(cfg)
        self.teacher = Backbone(cfg)

        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 0.999, cfg.max_steps+1,)

        self.step = 0
        self.create_queue()
            
    def create_queue(self):
        self.queue_dim = self.cfg.dino_head_out_dim if self.cfg.use_dino_head \
            else self.cfg.ecapa_embedding_dim
        self.register_buffer('queue', 
            torch.randn(3, self.cfg.queue_size, self.queue_dim)
        )
        self.queue = F.normalize(self.queue, dim=2)
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def enq_deq(self, keys):
        if torch.distributed.is_initialized():
            keys = concat_all_gather(keys)
        assert keys.shape[0] % 3 == 0
        kn, kf, ks = keys.chunk(3)
        sub_bs = kn.shape[0]
        ptr = int(self.queue_ptr)
        
        assert self.cfg.queue_size % sub_bs == 0
        self.queue[0, ptr:ptr+sub_bs, :] = kn
        self.queue[1, ptr:ptr+sub_bs, :] = kf
        self.queue[2, ptr:ptr+sub_bs, :] = ks

        ptr = (ptr + sub_bs) % self.cfg.queue_size  # move pointer
        self.queue_ptr[0] = ptr

    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_train_batch_end(self, *args, **kwargs):
        self.update_teacher(self.step)

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x):
        """
        Batch shuffle, for making use of BatchNorm.
        *** Only support DistributedDataParallel (DDP) model. ***
        """
        # gather from all gpus
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]

        num_gpus = batch_size_all // batch_size_this

        # random shuffle index
        idx_shuffle = torch.randperm(batch_size_all).cuda()

        # broadcast to all gpus
        torch.distributed.broadcast(idx_shuffle, src=0)

        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)

        # shuffled index for this gpu
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_shuffle.view(num_gpus, -1)[gpu_idx]

        return x_gather[idx_this], idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x, idx_unshuffle):
        """
        Undo batch shuffle.
        *** Only support DistributedDataParallel (DDP) model. ***
        """
        # gather from all gpus
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]

        num_gpus = batch_size_all // batch_size_this

        # restored index for this gpu
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_unshuffle.view(num_gpus, -1)[gpu_idx]

        return x_gather[idx_this]

    def forward(self, x: Tensor):
        assert x.shape[0] % 6 == 0
        q = torch.cat(x.chunk(6)[::2])
        q = self.student(q)
        q = F.normalize(q, dim=1) if self.cfg.norm_output else q
        with torch.no_grad():
            k = torch.cat(x.chunk(6)[1::2])
            if self.cfg.shuffle_bn:
                k, idx_unshuffle = self._batch_shuffle_ddp(k)
            k = self.teacher(k)
            k = F.normalize(k, dim=1) if self.cfg.norm_output else k
            if self.cfg.shuffle_bn:
                k = self._batch_unshuffle_ddp(k, idx_unshuffle)

        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        x_s_n, x_s_f, x_s_s = q.chunk(3)
        l_neg_n = torch.einsum('nc,ck->nk', [x_s_n, self.queue.detach()[[1, 2]].view(-1, self.queue_dim).T])
        l_neg_f = torch.einsum('nc,ck->nk', [x_s_f, self.queue.detach()[[0, 2]].view(-1, self.queue_dim).T])
        l_neg_s = torch.einsum('nc,ck->nk', [x_s_s, self.queue.detach()[[0, 1]].view(-1, self.queue_dim).T])
        l_neg = torch.cat([l_neg_n, l_neg_f, l_neg_s])
        logits = torch.cat([l_pos, l_neg], dim=1) / self.cfg.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        loss = F.cross_entropy(logits, labels)
        self.enq_deq(k)
        return loss
        

    def extract_embedding(self, x: Tensor, mode='teacher'):
        arch = getattr(self, mode)
        embedding = arch.extract_embedding(x)
        return embedding
    
    @staticmethod
    def build(
        cfg: EcapaTdnnSslSpV3ModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnSslSpV3Model(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'infonce_sp' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'EcapaTdnnSslSpV3Model load checkpoint {checkpoint} with {keys}')
        return model
