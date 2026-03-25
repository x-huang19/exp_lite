from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import Tensor

from src.module.FLDNet import CompositeLoss
from src.module.DeepLofar import DeepLofarModule, DeepLofarModuleConfig
from src.utils import print


@dataclass
class DeepLofarModelConfig(DeepLofarModuleConfig):
    det_loss_weight: float = 0.0
    rec_loss_weight: float = 1.0
    use_ls_loss: bool = True
    ls_loss_weight: float = 0.1
    saliency_mode: str = "bp"
    eps: float = 1e-9


def compute_saliency(
    model: "DeepLofarModel",
    x: Tensor,
    logits: Optional[Tensor] = None,
    mode: str = "bp",
    create_graph: bool = False,
) -> Tensor:
    if mode != "bp":
        raise NotImplementedError(f"unsupported saliency mode: {mode}")
    with torch.enable_grad():
        if not x.requires_grad:
            x = x.requires_grad_(True)
        if logits is None or not logits.requires_grad:
            logits = model.forward(x)
        score_h1 = logits[:, 1].sum()
        saliency = torch.autograd.grad(
            score_h1,
            x,
            retain_graph=True,
            create_graph=create_graph,
        )[0]
    return saliency


def compute_detection_loss(logits: Tensor, y_cls: Tensor) -> Tensor:
    return F.cross_entropy(logits, y_cls)


def compute_recovery_loss(saliency: Tensor, y_map: Tensor, y_cls: Tensor, eps: float = 1e-9) -> Tensor:
    if y_map.dim() == 3:
        y_map = y_map.unsqueeze(1)

    pos_indices = torch.nonzero(y_cls == 1, as_tuple=False).flatten()
    if pos_indices.numel() == 0:
        return saliency.new_tensor(0.0)

    losses = []
    for idx in pos_indices.tolist():
        pred_logits = saliency[idx].clamp(min=-30.0, max=30.0)
        target = y_map[idx]

        pos_mask = target > 0.5
        neg_mask = ~pos_mask
        pos_count = pos_mask.sum().float()
        neg_count = neg_mask.sum().float()
        total = pos_count + neg_count
        if pos_count.item() == 0 or neg_count.item() == 0:
            continue

        beta = neg_count / total
        pos_loss = beta * F.binary_cross_entropy_with_logits(
            pred_logits[pos_mask],
            target[pos_mask],
            reduction="mean",
        )
        neg_loss = (1.0 - beta) * F.binary_cross_entropy_with_logits(
            pred_logits[neg_mask],
            target[neg_mask],
            reduction="mean",
        )
        losses.append(pos_loss + neg_loss)

    if not losses:
        return saliency.new_tensor(0.0)
    return torch.stack(losses).mean()


def training_step(batch: Dict[str, Tensor], model: "DeepLofarModel", optimizer=None):
    outputs = model.training_step_core(batch["x"], batch["y_map"])
    if optimizer is not None:
        optimizer.zero_grad()
        outputs["loss"].backward()
        optimizer.step()
    return outputs


def validation_step(batch: Dict[str, Tensor], model: "DeepLofarModel"):
    return model.validation_step_core(batch["x"], batch["y_map"])


class DeepLofarModel(LightningModule):
    def __init__(self, cfg: DeepLofarModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = DeepLofarModule(cfg)
        self.ce_loss = nn.CrossEntropyLoss()
        self.ls_loss = CompositeLoss()

    def forward(self, x: Tensor) -> Tensor:
        return self.encoder.forward_logits(x)

    def forward_with_probs(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        logits = self.forward(x)
        probs = F.softmax(logits, dim=1)
        return logits, probs

    def compute_saliency(
        self,
        x: Tensor,
        logits: Optional[Tensor] = None,
        mode: Optional[str] = None,
        create_graph: bool = False,
    ) -> Tensor:
        return compute_saliency(self, x, logits, mode or self.cfg.saliency_mode, create_graph=create_graph)

    def recover(
        self,
        x: Tensor,
        logits: Optional[Tensor] = None,
        mode: Optional[str] = None,
        create_graph: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        saliency = self.compute_saliency(x, logits=logits, mode=mode, create_graph=create_graph)
        recovery_prob = torch.sigmoid(saliency.clamp(min=-30.0, max=30.0))
        return saliency, recovery_prob

    def derive_cls_label(self, y_map: Tensor) -> Tensor:
        if y_map.dim() == 4:
            y_map = y_map.squeeze(1)
        y_cls = (y_map.view(y_map.shape[0], -1).amax(dim=1) > 0.5).long()
        return y_cls

    def compute_detection_loss(self, logits: Tensor, y_cls: Tensor) -> Tensor:
        return self.ce_loss(logits, y_cls)

    def compute_recovery_loss(self, saliency: Tensor, y_map: Tensor, y_cls: Tensor) -> Tensor:
        return compute_recovery_loss(saliency, y_map, y_cls, eps=self.cfg.eps)

    def _shared_step(self, x: Tensor, y_map: Tensor, create_graph: bool) -> Dict[str, Tensor]:
        if y_map.dim() == 3:
            y_map = y_map.unsqueeze(1)

        with torch.enable_grad():
            with torch.cuda.amp.autocast(False):
                x = x.clone().detach().float().requires_grad_(True)
                y_map = y_map.float()
                logits, probs = self.forward_with_probs(x)
                saliency, recovery_prob = self.recover(
                    x,
                    logits=logits,
                    mode=self.cfg.saliency_mode,
                    create_graph=create_graph,
                )
                y_cls = self.derive_cls_label(y_map)
                loss_det = self.compute_detection_loss(logits, y_cls)
                loss_rec = self.compute_recovery_loss(saliency, y_map, y_cls)
                if self.cfg.use_ls_loss:
                    loss_ls = self.ls_loss(saliency.squeeze(1), y_map.squeeze(1))
                else:
                    loss_ls = saliency.new_tensor(0.0)
                loss = (
                    self.cfg.det_loss_weight * loss_det
                    + self.cfg.rec_loss_weight * loss_rec
                    + self.cfg.ls_loss_weight * loss_ls
                )

        return {
            "loss": loss,
            "loss_det": loss_det.detach(),
            "loss_rec": loss_rec.detach(),
            "loss_ls": loss_ls.detach(),
            "logits": logits,
            "probs": probs,
            "y_cls": y_cls,
            "y_map": y_map,
            "saliency": saliency,
            "recovery_prob": recovery_prob,
        }

    def training_step_core(self, x: Tensor, y_map: Tensor) -> Dict[str, Tensor]:
        return self._shared_step(x, y_map, create_graph=True)

    def validation_step_core(self, x: Tensor, y_map: Tensor) -> Dict[str, Tensor]:
        return self._shared_step(x, y_map, create_graph=False)

    @staticmethod
    def build(
        cfg: DeepLofarModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = DeepLofarModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location="cpu")
            sd = OrderedDict()
            for k, v in ckpt["state_dict"].items():
                sd[k[6:]] = v
            keys = model.load_state_dict(sd, strict=False)
            print(f"DeepLofarModel load checkpoint {checkpoint} with {keys}")
        return model
