from collections import OrderedDict
from dataclasses import dataclass
import copy

import torch
import torch.nn.functional as F
from torch import Tensor
from src.utils import print

from src.model.FLDNet import FLDNetModel, FLDNetModelConfig


@dataclass
class FLDNetMeanTModelConfig(FLDNetModelConfig):
    ema_decay: float = 0.999


class FLDNetMeanTModel(FLDNetModel):
    def __init__(
        self,
        cfg: FLDNetMeanTModelConfig
    ):
        super().__init__(cfg)
        self.student = self.encoder
        self.teacher = copy.deepcopy(self.encoder)
        self.ema_decay = cfg.ema_decay
        self._init_teacher()

    def _init_teacher(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
        self.teacher.eval()

    def _forward_logits_and_loss_with_encoder(self, encoder, x: Tensor, label: Tensor, frame_start: int = None):
        x = x.squeeze(1)
        label = label.squeeze(1)
        _, x, label, frame_start = self.preprocess_feat_with_frame_start(x, label, frame_start)
        x = encoder(x.unsqueeze(1))
        pred = torch.squeeze(x, dim=1)

        loss = self.loss(pred, label)
        if self.use_ls_loss:
            ls_loss = self.ls_loss(pred, label)
            loss = loss + ls_loss * self.ls_loss_weight
        else:
            ls_loss = torch.tensor(0.0, device=pred.device)

        return pred, loss, ls_loss, frame_start

    def _forward_logits_with_encoder(self, encoder, x: Tensor, label: Tensor, frame_start: int = None):
        x = x.squeeze(1)
        label = label.squeeze(1)
        _, x, label, frame_start = self.preprocess_feat_with_frame_start(x, label, frame_start)
        x = encoder(x.unsqueeze(1))
        pred = torch.squeeze(x, dim=1)
        return pred, frame_start

    def forward_pair(self, pos_x: Tensor, pos_label: Tensor, neg_x: Tensor, neg_label: Tensor):
        pos_pred_s, pos_loss, _, frame_start = self._forward_logits_and_loss_with_encoder(
            self.student, pos_x, pos_label, None
        )
        neg_pred_s, neg_loss, _, _ = self._forward_logits_and_loss_with_encoder(
            self.student, neg_x, neg_label, frame_start
        )

        with torch.no_grad():
            teacher_pos_pred, _ = self._forward_logits_with_encoder(
                self.teacher, pos_x.detach().clone(), pos_label.detach().clone(), frame_start
            )

        consistency = F.mse_loss(neg_pred_s, teacher_pos_pred)
        total_loss = pos_loss + neg_loss + consistency * self.pair_consistency_weight
        return consistency, total_loss

    def _update_ema_teacher(self):
        m = self.ema_decay
        with torch.no_grad():
            for p_t, p_s in zip(self.teacher.parameters(), self.student.parameters()):
                p_t.data.mul_(m).add_((1 - m) * p_s.detach().data)
            for b_t, b_s in zip(self.teacher.buffers(), self.student.buffers()):
                b_t.copy_(b_s)

    @staticmethod
    def build(
        cfg: FLDNetMeanTModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = FLDNetMeanTModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                key = k[6:]
                if key.endswith("attn_mask"):
                    continue
                sd[key] = v
            keys = model.load_state_dict(sd, strict=False)
            print(f'FLDNetMeanTModel load checkpoint {checkpoint} with {keys}')
            model._init_teacher()

        return model
