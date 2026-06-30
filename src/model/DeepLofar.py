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
from src.model.FLDNet import extract_compensated_spectrum
from src.utils import print


@dataclass
class DeepLofarModelConfig(DeepLofarModuleConfig):
    frame_num_max: int = 64
    freq_num: int = 256
    is_random_length_train: bool = False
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
    with torch.inference_mode(False), torch.enable_grad():
        if not x.requires_grad:
            x = x.requires_grad_(True)
        if logits is None or not logits.requires_grad:
            logits = model.forward(x)
        if logits.dim() == 1:
            score_h1 = logits.sum()
        elif logits.shape[1] == 1:
            score_h1 = logits[:, 0].sum()
        else:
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
    ls_loss, loss = model.forward_train(batch["x"], batch["y_map"])
    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {"ls_loss": ls_loss, "loss": loss}


def validation_step(batch: Dict[str, Tensor], model: "DeepLofarModel"):
    return model.forward_val(batch["x"], batch["y_map"])


class DeepLofarModel(LightningModule):
    def __init__(self, cfg: DeepLofarModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = DeepLofarModule(cfg)
        self.loss = nn.BCEWithLogitsLoss()
        self.ls_loss = CompositeLoss()
        self.use_ls_loss = cfg.use_ls_loss
        self.ls_loss_weight = cfg.ls_loss_weight
        self.sigmoid = nn.Sigmoid()
        self.frame_num_max = cfg.frame_num_max
        self.freq_num = cfg.freq_num
        self.is_random_length_train = cfg.is_random_length_train
        self.requires_input_grad = True

    def forward_class_logits(self, x: Tensor) -> Tensor:
        return self.encoder.forward_logits(x)

    def _forward_map_logits(self, x: Tensor, create_graph: bool = False) -> Tensor:
        with torch.inference_mode(False), torch.enable_grad():
            x = x.float().requires_grad_(True)
            logits = self.forward_class_logits(x)
            saliency = self.compute_saliency(
                x,
                logits=logits,
                mode=self.cfg.saliency_mode,
                create_graph=create_graph,
            )
            return saliency.clamp(min=-30.0, max=30.0)

    def preprocess_feat(self, x: Tensor, label: Tensor):
        _, T, _ = x.shape
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2))
        x = x.transpose(1, 2)
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()

        if not self.is_random_length_train:
            if T == self.frame_num_max:
                frame_start = 0
            else:
                frame_start = torch.randint(0, T - self.frame_num_max, (1,), device=x.device).item()
            x_norm_global = x_norm_global[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
            label = label[:, frame_start:frame_start + self.frame_num_max, :self.freq_num]
        else:
            x_norm_global = x_norm_global[:, :, :self.freq_num]
            label = label[:, :, :self.freq_num]
        return x_feat, x_norm_global, label

    def preprocess_inference(self, x: Tensor, label: Tensor):
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2))
        x = x.transpose(1, 2)
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()
        x_norm_global = x_norm_global[:, :, :self.freq_num]
        label = label[:, :, :self.freq_num]
        return x_feat, x_norm_global, label

    def preprocess_x(self, x: Tensor):
        x, x_norm_global = extract_compensated_spectrum(x.transpose(1, 2))
        x = x.transpose(1, 2)
        x_norm_global = x_norm_global.transpose(1, 2)
        x_feat = x_norm_global.clone()
        x_norm_global = x_norm_global[:, :, :self.freq_num]
        return x_feat, x_norm_global

    def forward(self, x: Tensor) -> Tensor:
        pred = self._forward_map_logits(x, create_graph=False)
        return self.sigmoid(pred)

    def forward_with_probs(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        logits = self.forward_class_logits(x)
        if logits.shape[1] == 1:
            pos_prob = torch.sigmoid(logits)
            probs = torch.cat([1.0 - pos_prob, pos_prob], dim=1)
        else:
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

    def compute_recovery_loss(self, saliency: Tensor, y_map: Tensor, y_cls: Tensor) -> Tensor:
        return compute_recovery_loss(saliency, y_map, y_cls, eps=self.cfg.eps)

    def forward_train(self, x: Tensor, label: Tensor):
        x = x.squeeze(1)
        label = label.squeeze(1)
        _, x, label = self.preprocess_feat(x, label)

        with torch.inference_mode(False), torch.enable_grad():
            with torch.cuda.amp.autocast(False):
                pred = self._forward_map_logits(x.unsqueeze(1), create_graph=True).squeeze(1)
                loss = self.loss(pred, label)
                if self.use_ls_loss:
                    ls_loss = self.ls_loss(pred, label)
                    loss = loss + ls_loss * self.ls_loss_weight
                else:
                    ls_loss = torch.tensor(0.0, device=pred.device)
        return ls_loss, loss

    def forward_val(self, x: Tensor, label: Tensor):
        x = x.squeeze(1)
        label = label.squeeze(1)
        _, x, label = self.preprocess_feat(x, label)

        with torch.inference_mode(False), torch.enable_grad():
            with torch.cuda.amp.autocast(False):
                pred = self._forward_map_logits(x.unsqueeze(1), create_graph=False).squeeze(1)
                loss = self.loss(pred, label)
                if self.use_ls_loss:
                    ls_loss = self.ls_loss(pred, label)
                    loss = loss + ls_loss * self.ls_loss_weight
                else:
                    ls_loss = torch.tensor(0.0, device=pred.device)
        return ls_loss, loss, self.sigmoid(pred), label

    def forward_inference(self, x: Tensor, label: Tensor, return_features: bool = False):
        x = x.squeeze(1)
        label = label.squeeze(1)
        x_feat, x, label = self.preprocess_inference(x, label)
        with torch.inference_mode(False), torch.enable_grad():
            pred = self._forward_map_logits(x.unsqueeze(1), create_graph=False).squeeze(1)
        if return_features:
            return x_feat, self.sigmoid(pred), label, None
        return x_feat, self.sigmoid(pred), label

    def forward_inference_x(self, x: Tensor):
        x = x.squeeze(1)
        x_feat, x = self.preprocess_x(x)
        with torch.inference_mode(False), torch.enable_grad():
            pred = self._forward_map_logits(x.unsqueeze(1), create_graph=False).squeeze(1)
        return x_feat, self.sigmoid(pred)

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
