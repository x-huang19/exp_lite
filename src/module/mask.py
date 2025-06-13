from dataclasses import dataclass
from typing import Tuple
from einops import rearrange
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random

def block_masking(x: torch.Tensor, ratio, value, size_h, size_w, ):
    if ratio == 0:
        return x, None
    assert len(x.shape) == 3, f'invalid input shape {x.shape}'
    B, H, W = x.shape
    # assert H % size_h == 0 and W % size_w == 0, \
    #     f'invalid input and path size: {H}, {W}, {size_h}, {size_w}'
    h, w = H // size_h, W // size_w
    H_, W_ = h * size_h, w * size_w
    patch_num = h*w
    mask_ids = random.sample(range(patch_num), int(patch_num*ratio))
    mask = torch.zeros(B, patch_num, size_h, size_w, dtype=torch.bool)
    mask[:, mask_ids] = True
    mask = torch.einsum('bhwpq->bhpwq', mask.reshape(B, h, w, size_h, size_w))
    mask = F.pad(mask.reshape(B, H_, W_), (0,W-W_,0,H-H_,0,0))
    x_m = x.clone()
    x_m[mask] = value
    return x_m, mask

@dataclass
class MaskModuleConfig:
    mask_axis: int = 1
    mask_prob: float = 0.1
    mask_length: int = 10
    mask_distribution: str = 'static'
    mask_type: str = 'constant'
    mask_value: float = 0.
    mask_min_mask: int = 0
    mask_no_overlap: bool = False
    mask_min_space: int = 0

class MaskModule(nn.Module):
    def __init__(
        self,
        cfg: MaskModuleConfig
    ):
        super().__init__()
        self.axis = cfg.mask_axis
        assert self.axis in [1, 2], f'invalid mask axis: {self.axis}'
        self.prob = cfg.mask_prob
        self.length = cfg.mask_length
        self.mask_distribution = cfg.mask_distribution
        self.mask_type = cfg.mask_type
        self.mask_value = cfg.mask_value if cfg.mask_type == 'constant' \
            else nn.Parameter(torch.zeros(cfg.mask_value))
        self.min_mask = cfg.mask_min_mask
        self.no_overlap = cfg.mask_no_overlap
        self.min_space = cfg.mask_min_space

    @staticmethod
    def compute_mask_indices(
        shape: Tuple[int, int],
        mask_prob: float,
        mask_length: int,
        mask_type: str = "static",
        min_masks: int = 0,
        no_overlap: bool = False,
        min_space: int = 0,
    ) -> np.ndarray:
        """
        Computes random mask spans for a given shape

        Args:
            shape: the the shape for which to compute masks.
                should be of size 2 where first element is batch size and 2nd is timesteps
            padding_mask: optional padding mask of the same size as shape, which will prevent masking padded elements
            mask_prob: probability for each token to be chosen as start of the span to be masked. this will be multiplied by
                number of timesteps divided by length of mask span to mask approximately this percentage of all elements.
                however due to overlaps, the actual number will be smaller (unless no_overlap is True)
            mask_type: how to compute mask lengths
                static = fixed size
                uniform = sample from uniform distribution [mask_other, mask_length*2]
                normal = sample from normal distribution with mean mask_length and stdev mask_other. mask is min 1 element
                poisson = sample from possion distribution with lambda = mask length
            min_masks: minimum number of masked spans
            no_overlap: if false, will switch to an alternative recursive algorithm that prevents spans from overlapping
            min_space: only used if no_overlap is True, this is how many elements to keep unmasked between spans
        """
        bsz, all_sz = shape
        mask = np.full((bsz, all_sz), False)

        all_num_mask = int(
            # add a random number for probabilistic rounding
            mask_prob * all_sz / float(mask_length)
            + np.random.rand()
        )

        all_num_mask = max(min_masks, all_num_mask)

        mask_idcs = []
        for i in range(bsz):
            sz = all_sz
            num_mask = all_num_mask

            if mask_type == "static":
                lengths = np.full(num_mask, mask_length)
            elif mask_type == "uniform":
                lengths = np.random.randint(0, mask_length * 2 + 1, size=num_mask)
            elif mask_type == "normal":
                lengths = np.random.normal(mask_length, 0, size=num_mask)
                lengths = [max(1, int(round(x))) for x in lengths]
            elif mask_type == "poisson":
                lengths = np.random.poisson(mask_length, size=num_mask)
                lengths = [int(round(x)) for x in lengths]
            else:
                raise Exception("unknown mask selection " + mask_type)

            if sum(lengths) == 0:
                lengths[0] = min(mask_length, sz - 1)

            if no_overlap:
                mask_idc = []

                def arrange(s, e, length, keep_length):
                    span_start = np.random.randint(s, e - length)
                    mask_idc.extend(span_start + i for i in range(length))
                    new_parts = []
                    if span_start - s - min_space >= keep_length:
                        new_parts.append((s, span_start - min_space + 1))
                    if e - span_start - keep_length - min_space > keep_length:
                        new_parts.append((span_start + length + min_space, e))
                    return new_parts

                parts = [(0, sz)]
                min_length = min(lengths)
                for length in sorted(lengths, reverse=True):
                    lens = np.fromiter(
                        (e - s if e - s >= length + min_space else 0 for s, e in parts),
                        np.int,
                    )
                    l_sum = np.sum(lens)
                    if l_sum == 0:
                        break
                    probs = lens / np.sum(lens)
                    c = np.random.choice(len(parts), p=probs)
                    s, e = parts.pop(c)
                    parts.extend(arrange(s, e, length, min_length))
                mask_idc = np.asarray(mask_idc)
            else:
                min_len = min(lengths)
                if sz - min_len <= num_mask:
                    min_len = sz - num_mask - 1

                mask_idc = np.random.choice(sz - min_len, num_mask, replace=False)

                mask_idc = np.asarray(
                    [
                        mask_idc[j] + offset
                        for j in range(len(mask_idc))
                        for offset in range(lengths[j])
                    ]
                )
            mask_idcs.append(np.unique(mask_idc[mask_idc < sz]))

        min_len = min([len(m) for m in mask_idcs])
        for i, mask_idc in enumerate(mask_idcs):
            if len(mask_idc) > min_len:
                mask_idc = np.random.choice(mask_idc, min_len, replace=False)
            mask[i, mask_idc] = True

        return mask

    def forward(self, x, mask=None, do_mask=True):
        if self.prob > 0 and do_mask: 
            if mask is None:
                B, T, F = x.shape
                X = T if self.axis == 1 else F
                mask = self.compute_mask_indices(
                    [B, X],
                    self.prob,
                    self.length,
                    self.mask_distribution,
                    self.min_mask,
                    self.no_overlap,
                    self.min_space
                )
            if self.axis == 1:
                x[mask] = self.mask_value
            else:
                x = rearrange(x, 'b f t -> b t f')
                x[mask] = self.mask_value
                x = rearrange(x, 'b t f -> b f t')
            return x, mask
        else:
            return x, None
