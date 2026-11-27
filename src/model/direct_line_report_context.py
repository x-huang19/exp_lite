"""Read a frozen line-query center and its same-frame spectral evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from src.model.direct_line_query import BAND_ORIGIN


def sample_decoder(features, hz):
    """Sample [batch, channel, time, frequency] at [batch, slot, time] centers."""
    grid = (hz.transpose(1, 2) - BAND_ORIGIN).clamp(0, features.shape[-1] - 1)
    lower = grid.long()
    upper = (lower + 1).clamp_max(features.shape[-1] - 1)
    spectra = features.permute(0, 2, 3, 1)
    lower_value = spectra.gather(2, lower[..., None].expand(-1, -1, -1, spectra.shape[-1]))
    upper_value = spectra.gather(2, upper[..., None].expand_as(lower_value))
    local = torch.lerp(lower_value.float(), upper_value.float(), (grid - lower)[..., None])
    return local.to(features.dtype).transpose(1, 2)


class SameFrameReportResidual(nn.Module):
    def __init__(self, channels, *, same_frame):
        super().__init__()
        self.same_frame = same_frame
        self.embed = nn.Linear(96 + 1 + channels, 32)
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, hz, local):
        center = 2 * (hz - BAND_ORIGIN) / 255 - 1
        inputs = torch.cat((features, center[..., None], local), dim=-1)
        return self.read_embedded(self.embed(inputs))

    def read_embedded(self, embedded):
        own = F.gelu(embedded).transpose(1, 2)  # batch, frame, slot, channel
        # Attention with only the current slot has one value with weight one.
        context = F.scaled_dot_product_attention(own, own, own) if self.same_frame else own
        return self.output(torch.cat((own, context), dim=-1)).squeeze(-1).transpose(1, 2).float()
