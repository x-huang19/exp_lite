from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeepLofarModuleConfig:
    backbone: str = "alexnet"
    in_channels: int = 1
    num_classes: int = 1
    classifier_hidden_dim: int = 1024
    dropout: float = 0.5
    alexnet_channels: tuple = (64, 192, 384, 256, 256)
    vgg_channels: tuple = (64, 128, 256, 512, 512)
    vgg_layers: tuple = (2, 2, 3, 3, 3)
    pool_out_size: tuple = (4, 4)


class ConvBnRelu(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeepLofarModule(nn.Module):
    def __init__(self, cfg: DeepLofarModuleConfig):
        super().__init__()
        self.cfg = cfg

        if cfg.num_classes not in (1, 2):
            raise ValueError(f"DeepLofarModule expects num_classes in (1, 2), got {cfg.num_classes}")

        backbone = cfg.backbone.lower()
        if backbone == "alexnet":
            feature_dim = cfg.alexnet_channels[-1]
            self.features = self._build_alexnet_backbone()
        elif backbone == "vgg":
            feature_dim = cfg.vgg_channels[-1]
            self.features = self._build_vgg_backbone()
        else:
            raise ValueError(f"unsupported backbone: {cfg.backbone}")

        self.pool = nn.AdaptiveAvgPool2d(cfg.pool_out_size)
        pooled_dim = feature_dim * cfg.pool_out_size[0] * cfg.pool_out_size[1]
        self.classifier = nn.Sequential(
            nn.Dropout(p=cfg.dropout),
            nn.Linear(pooled_dim, cfg.classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=cfg.dropout),
            nn.Linear(cfg.classifier_hidden_dim, cfg.classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.classifier_hidden_dim, cfg.num_classes, bias=False),
        )

    def _build_alexnet_backbone(self) -> nn.Sequential:
        c1, c2, c3, c4, c5 = self.cfg.alexnet_channels
        in_channels = self.cfg.in_channels
        return nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(c1, c2, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c4, c5, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

    def _build_vgg_backbone(self) -> nn.Sequential:
        layers = []
        in_channels = self.cfg.in_channels
        for out_channels, depth in zip(self.cfg.vgg_channels, self.cfg.vgg_layers):
            for _ in range(depth):
                layers.append(ConvBnRelu(in_channels, out_channels))
                in_channels = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = self.pool(feat)
        feat = torch.flatten(feat, 1)
        logits = self.classifier(feat)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(x)

    def forward_with_probs(self, x: torch.Tensor):
        logits = self.forward_logits(x)
        probs = F.softmax(logits, dim=1)
        return logits, probs

    def recover(self, x: torch.Tensor):
        x_for_grad = x.detach().clone().requires_grad_(True)
        logits = self.forward_logits(x_for_grad)
        probs = F.softmax(logits, dim=1)

        h1_score = logits[:, 1].sum()
        saliency = torch.autograd.grad(h1_score, x_for_grad, retain_graph=False, create_graph=False)[0]
        recovery_prob = torch.sigmoid(saliency)

        return logits, probs, saliency, recovery_prob


__all__ = ["DeepLofarModuleConfig", "DeepLofarModule"]
