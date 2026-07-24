"""Evidence-constrained, bounded global correction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidenceBoundedResidual(nn.Module):
    def __init__(self, channels: int, evidence_floor: float = 0.1, gamma_max: float = 0.2,
                 pool_kernel=(5, 3), detach_evidence: bool = True):
        super().__init__()
        self.evidence_floor = float(evidence_floor)
        self.gamma_max = float(gamma_max)
        self.pool_kernel = tuple(pool_kernel)
        self.detach_evidence = bool(detach_evidence)
        self.delta_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.gamma_param = nn.Parameter(torch.zeros(()))

    def forward(self, local_feature: torch.Tensor, global_feature: torch.Tensor,
                local_logits: torch.Tensor):
        evidence = torch.sigmoid(local_logits)
        evidence = F.max_pool2d(
            evidence, kernel_size=self.pool_kernel, stride=1,
            padding=(self.pool_kernel[0] // 2, self.pool_kernel[1] // 2),
        )
        evidence = F.interpolate(evidence, size=local_feature.shape[-2:], mode="bilinear", align_corners=False)
        if self.detach_evidence:
            evidence = evidence.detach()
        support = self.evidence_floor + (1.0 - self.evidence_floor) * evidence
        delta = self.delta_proj(global_feature - local_feature)
        gamma = self.gamma_max * torch.tanh(self.gamma_param)
        bottleneck = local_feature + gamma * support * delta
        logs = {
            "fusion_gamma": gamma,
            "fusion_support_mean": support.mean().detach(),
            "fusion_support_background_mean": support[(evidence < 0.5).expand_as(support)].mean().detach()
            if (evidence < 0.5).any() else support.mean().detach(),
            "fusion_delta_abs_mean": delta.abs().mean().detach(),
            "support": support,
        }
        return bottleneck, logs

