"""CAU-Net paper reproduction (JMSE 2026, 14, 1511, Tables 2/3).

All tensors use exp_lite's [B,C,T,F]; paper kernels are listed as [F,T].
Auxiliary implementation choices awaiting Supplement S4 are documented in
.trellis/tasks/10-22-weak-dynamic-v4/research/cau-reproduction.md.
"""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalContinuityModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels),
            nn.Conv2d(channels, channels, (9, 1), padding=(8, 0), dilation=(2, 1), groups=channels),
            nn.Conv2d(channels, channels, (11, 1), padding=(20, 0), dilation=(4, 1), groups=channels),
            nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels),
        ])
        self.context = nn.Sequential(nn.Conv2d(4*channels, channels, 1, bias=False),
                                     nn.BatchNorm2d(channels), nn.GELU(),
                                     nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels))
        self.gate = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        context = self.context(torch.cat([branch(x) for branch in self.branches], dim=1))
        return x + context * self.gate(x).sigmoid()


class NoiseAwareEnhancement(nn.Module):
    def __init__(self):
        super().__init__()
        self.scales = nn.ModuleList([nn.Conv2d(1, 8, k, padding=k//2) for k in (3, 5, 7)])
        self.residual = nn.Sequential(nn.Conv2d(24, 8, 1), nn.ReLU(), nn.Conv2d(8, 1, 3, padding=1))
        self.statistics = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 8), nn.Sigmoid())

    def forward(self, amplitude):
        raw = 10 * torch.log10(amplitude.float().square().clamp_min(1e-12))
        mean = raw.mean(dim=(-2, -1), keepdim=True)
        std = raw.std(dim=(-2, -1), unbiased=False, keepdim=True)
        standardized = (raw - mean) / (std + 1e-8)
        gamma = self.statistics(torch.cat([mean.flatten(1), std.flatten(1)], dim=1)).mean(1)[:, None, None, None]
        residual = self.residual(torch.cat([F.relu(branch(standardized)) for branch in self.scales], dim=1))
        return standardized + gamma * residual


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


class SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weights = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, max(1, channels//8), 1),
                                     nn.ReLU(), nn.Conv2d(max(1, channels//8), channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.weights(x)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        return x * self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)).sigmoid()


class AttentionSkip(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels//2)
        self.encoder = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.BatchNorm2d(hidden))
        self.decoder = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.BatchNorm2d(hidden))
        self.mask = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, encoder, decoder):
        return encoder * self.mask(self.encoder(encoder) + self.decoder(decoder))


class CAUNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.enhancement = NoiseAwareEnhancement()
        self.encoders = nn.ModuleList([nn.Sequential(conv_block(a, b), TemporalContinuityModule(b), SqueezeExcitation(b))
                                       for a, b in ((1,8), (8,16), (16,32))])
        self.bottleneck = nn.Sequential(conv_block(32,64), SpatialAttention(), TemporalContinuityModule(64))
        self.up = nn.ModuleList([nn.ConvTranspose2d(a,b,2,stride=2) for a,b in ((64,32),(32,16),(16,8))])
        self.skips = nn.ModuleList([AttentionSkip(c) for c in (32,16,8)])
        self.decoders = nn.ModuleList([nn.Sequential(conv_block(2*c,c), TemporalContinuityModule(c)) for c in (32,16,8)])
        self.head = nn.Conv2d(8,1,1)

    def forward(self, x):
        height, width = x.shape[-2:]
        # Padding, never resizing the physical grid. The final logits are cropped.
        x = F.pad(x, (0, (-width)%8, 0, (-height)%8), mode='replicate')
        x = self.enhancement(x)
        features = []
        for encoder in self.encoders:
            x = encoder(x)
            features.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, attention, decoder, skip in zip(self.up, self.skips, self.decoders, reversed(features)):
            x = up(x)
            x = decoder(torch.cat([x, attention(skip, x)], dim=1))
        return self.head(x)[..., :height, :width]
