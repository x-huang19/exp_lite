from abc import abstractmethod
from dataclasses import dataclass
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, tensor
# from einops import rearrange
# from speechbrain.lobes.models.ECAPA_TDNN import AttentiveStatisticsPooling


BN2FN = {
    'bn1d': nn.BatchNorm1d,
    'bn2d': nn.BatchNorm2d
}

ACT2FN = {
    'gelu': nn.GELU,
    'relu': nn.ReLU,
    'leakyrelu': nn.LeakyReLU
}

# pooling layers
class StatPool(nn.Module):
    def __init__(
        self,
        dim: int = 2
    ):
        super().__init__()
        self.dim = dim
    
    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        pass

class MeanStatPool(StatPool):
    def forward(self, x: Tensor) -> Tensor:
        return x.mean(dim = self.dim)

class MeanStdStatPool(StatPool):
    def forward(self, x: Tensor) -> Tensor:
        return torch.cat(torch.std_mean(x, dim = self.dim), dim=1)

class MeanVarStatPool(StatPool):
    def forward(self, x: Tensor) -> Tensor:
        return torch.cat(torch.var_mean(x, dim = self.dim), dim=1)

class AttentiveStatPool(nn.Module):
    def __init__(
        self,
        channels: int,
        dim: int = 1,
        attention_channels: int = 128, 
        sb_version: bool = False
    ):
        super().__init__()
        self.sb_version = sb_version
        if not sb_version:
            self.eps = 1e-12
            self.attention = nn.Sequential( 
                nn.Conv1d(channels*3, attention_channels, 1, 1),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(attention_channels),
                nn.Tanh(),
                nn.Conv1d(attention_channels, channels, 1, 1)
            )
        # else:
        #     self.pooling = AttentiveStatisticsPooling(channels)
        self.dim = dim # channel dim

    @staticmethod
    def _mean_std(x: Tensor, m, dim=2, eps=1e-12):
        mean = (m * x).sum(dim)
        std = (m * (x-mean.unsqueeze(dim)).pow(2)
            ).sum(dim).clamp(eps).sqrt()
        return mean, std
    
    def forward(self, x: Tensor) -> Tensor:
        assert len(x.shape) == 3, f"input shape should be B,C,T or B,T,C"
        
        if self.dim == 1:
            pass
        elif self.dim == 2:
            x = x.transpose(1, 2)
        else:
            raise ValueError("can only pool dimension 1 or 2")
        if not self.sb_version:
            L = x.shape[-1]
            m = torch.ones_like(x) / L
            mean, std = self._mean_std(x, m, eps=self.eps)
            mean = mean.unsqueeze(2).repeat(1, 1, L)
            std = std.unsqueeze(2).repeat(1, 1, L)
            attn = torch.cat([x, mean, std], dim=1)
            attn = self.attention(attn).softmax(2)
            mean, std = self._mean_std(x, attn)
            x = torch.cat((mean, std), dim=1)
        else:
            x = self.pooling(x).squeeze_(-1)
        return x

# class ChannelWiseCorrelationPooling(nn.Module):
#     def __init__(self, inplanes, planes=64, map_out=8, f_r=2, dropout=0.25):
#         super().__init__()
#         self.f_r = f_r
#         self.planes = planes
#         self.dropout = nn.Dropout2d(p=dropout)
#         self.L = nn.Parameter(
#             torch.randn(map_out // f_r, inplanes, planes).type(torch.FloatTensor)
#         ) #f x c x c'
#         nn.init.xavier_normal_(self.L)
#         index_matrix = torch.triu(torch.ones(planes,planes),diagonal=1)
#         self.index_matrix_flatten = torch.where(
#             torch.flatten(index_matrix) == 1)[0].clone().detach().requires_grad_(False)
       
#     def forward(self, x: Tensor) -> Tensor:
#         b, c, f, t = x.size()
#         x = self.dropout(x)
#         x = rearrange(x, 'b c (f p) t -> b f (p t) c', p = self.f_r)
#         x = torch.matmul(x, self.L) # b x f x t x c'
#         x_mat = rearrange(x, 'b f t c -> b f c t')
#         x_mean = torch.mean(x_mat, dim=-1, keepdim=True)
#         x_std = torch.std(x_mat, dim=-1, keepdim=True).clamp(min=1e-5)
#         x_mat = (x_mat - x_mean) / x_std
#         x = rearrange(x_mat, 'b f t c -> b f c t')
#         out = torch.triu(torch.matmul(x_mat,x)/(t*self.f_r),diagonal=1)
#         out = torch.flatten(out, start_dim=2)[:,:,self.index_matrix_flatten]
#         out = torch.flatten(out, start_dim=1)
#         return out

class PreEmphasis(torch.nn.Module):

    def __init__(self, coef: float = 0.97, version=1):
        super().__init__()
        self.coef = coef
        # make kernel
        # In pytorch, the convolution operation uses cross-correlation. So, filter is flipped.
        self.register_buffer(
            'flipped_filter', torch.tensor([-self.coef, 1.], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        )
        self.forward = self.forward_v1 if version == 1 else \
            self.forward_v2 if version == 2 else \
            self.forward_v3 if version == 3 else None
        assert self.forward is not None

    def forward_v1(self, input: torch.Tensor) -> torch.Tensor:
        assert len(input.shape) == 3, f'The number of dimensions of input tensor must be 3, but got {len(input.shape)}'
        assert input.shape[1] == 1, f'input tensor shoud be [B, 1, T] shape!, but got {input.shape[1]}'
        # reflect padding to match lengths of in/out
        input = F.pad(input, (1, 0), 'reflect')
        return F.conv1d(input, self.flipped_filter).squeeze(1)

    def forward_v2(self, input: torch.Tensor) -> torch.Tensor:
        assert len(input.shape) == 3, 'The number of dimensions of input tensor must be 3!'
        assert input.shape[1] == 1, 'input tensor shoud be [B, 1, T] shape!'
        # reflect padding to match lengths of in/out
        # input = F.pad(input, (1, 0), 'reflect')
        input = torch.cat([input[:, :, 1].reshape(1, 1, -1), input], 2)
        return F.conv1d(input, self.flipped_filter).squeeze(1)

    def forward_v3(self, input: torch.Tensor) -> torch.Tensor:
        assert len(input.shape) == 3, 'The number of dimensions of input tensor must be 3!'
        assert input.shape[1] == 1, 'input tensor shoud be [B, 1, T] shape!'
        # reflect padding to match lengths of in/out
        # input = F.pad(input, (1, 0), 'reflect')
        wav = input[..., 1:] - self.coef * input[..., :-1]
        return wav.squeeze(1)

class PreEmphasisV2(torch.nn.Module):

    def __init__(self, coef: float = 0.97):
        super().__init__()
        self.coef = coef
        # make kernel
        # In pytorch, the convolution operation uses cross-correlation. So, filter is flipped.
        self.register_buffer(
            'flipped_filter', torch.tensor([-self.coef, 1.], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert len(input.shape) == 3, 'The number of dimensions of input tensor must be 3!'
        assert input.shape[1] == 1, 'input tensor shoud be [B, 1, T] shape!'
        # reflect padding to match lengths of in/out
        # input = F.pad(input, (1, 0), 'reflect')
        input = torch.cat([input[:, :, 1].reshape(1, 1, -1), input], 2)
        return F.conv1d(input, self.flipped_filter).squeeze(1)

class SqueezeLayer(nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = dim
    
    def forward(self, x: Tensor):
        return x.squeeze(self.dim)

class LogLayer(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    
    def forward(self, x: Tensor):
        return (x+self.eps).log()

class TransposeLayer(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.d1 = dim1
        self.d2 = dim2
    
    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(self.d1, self.d2)

class FlattenLayer(nn.Module):
    def __init__(self, start, stop):
        super().__init__()
        self.d1 = start
        self.d2 = stop

    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(self.d1, self.d2)
    
class ClassifyLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.FloatTensor(
                out_dim,
                in_dim
            ), 
            requires_grad=True
        )
    
    def forward(self, x):
        return F.linear(
            F.normalize(x, eps=1e-6), 
            F.normalize(self.weight, eps=1e-6)
        )

class FeatDiffLayer(nn.Module):
    def __init__(self, offsets):
        super().__init__()
        self.offsets = offsets
    
    def forward(self, x):
        xs = [x]
        for i in self.offsets:
            xs.append(x-torch.roll(x, i, 1))
        return torch.stack(xs, 1)

class MaskLayer(nn.Module):
    def __init__(
        self, 
        mask_type: str,
        mask_ratio: float
    ):
        super().__init__()
        self.mask_type = mask_type
        assert self.mask_type in ['block'], f'invalid mask type {self.mask_type}'
        self.mask_ratio = mask_ratio
        assert mask_ratio > 0 and mask_ratio < 1, \
            f'mask ratio should in (0, 1), got {mask_ratio}'

    def forward(self, x: Tensor) -> Tensor:
        if self.mask_type == 'block':
            pass

class FilterLayer(nn.Module):
    def __init__(
        self,
        filter_type: str,
        filter_size: int
    ):
        super().__init__()
        assert filter_size % 2 == 1, \
            f'filter size must be odd, but got {filter_size}'
        
        self.padding = filter_size // 2
        self.kernel = torch.zeros(1, 1, filter_size, filter_size)
        if filter_type == 'hp_laplacian':
            filter_center = filter_size // 2
            for i in range(filter_size):
                for j in range(filter_size):
                    x = i - filter_center
                    y = j - filter_center
                    self.kernel[0, 0, i, j] = -1 if x * x + y * y == 0 else 4 - x * x - y * y
        elif filter_type == 'lp_gaussian':
            filter_center = filter_size // 2
            x, y = torch.meshgrid(torch.arange(filter_size) - filter_center, torch.arange(filter_size) - filter_center)
            kernel = (x ** 2 + y ** 2) / (2 * 0.001 ** 2)
        else:
            raise ValueError(f'invalid filter type {filter_type}')
        print(self.kernel)
    
    def forward(self, x: Tensor) -> Tensor:
        if len(x.shape) == 3: # B F T
            return F.conv2d(x.unsqueeze(1), self.kernel, padding=self.padding)
        elif len(x.shape) == 4:
            return F.conv2d(x, self.kernel, padding=self.padding)
        else:
            raise ValueError(f'invalid input shape {x.shape}')

class EmbeddingQueue(nn.Module):
    def __init__(
        self, 
        max_size: int = 10,
        embedding_dim: int = 512
    ):
        super().__init__()
        self.max_size = max_size
        self.embedding_dim = embedding_dim
        self.queue = nn.Parameter(
            torch.randn(max_size, embedding_dim), requires_grad=False
        )
        F.normalize(self.queue)
        self.queue_ptr = nn.Parameter(
            torch.zeros(1, dtype=torch.long), requires_grad=False
        )

    @torch.no_grad()
    def update(self, new_embedding: Tensor):
        new_embedding = concat_all_gather(new_embedding)
        B, E = new_embedding.shape
        assert B <= self.max_size, f'B={B} max={self.max_size}'
        assert E == self.embedding_dim, f'E={E} max={self.embedding_dim}'
        ptr = int(self.queue_ptr)
        next_ptr = ptr + B
        if next_ptr > self.max_size:
            self.queue[ptr:, :] = new_embedding[:self.max_size-ptr]
            self.queue_ptr[0] = 0
        else:
            self.queue[ptr:ptr + B, :] = new_embedding
            self.queue_ptr[0] = (ptr + B) % self.max_size

    def get_batch(self, batch_size):
        return self.queue[torch.randint(0, self.max_size, (batch_size, ))]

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

class PositionEncoding(nn.Module):
    # from https://github.com/jayparks/transformer/blob/master/transformer/modules.py
    # with slight modification
    def __init__(self, max_seq_len, embedding_dim):
        super().__init__()
        pos_enc = np.array(
            [[pos / np.power(10000, 2.0 * (j // 2) / embedding_dim) for j in range(embedding_dim)]
            for pos in range(max_seq_len)])
        pos_enc[:, 0::2] = np.sin(pos_enc[:, 0::2])
        pos_enc[:, 1::2] = np.cos(pos_enc[:, 1::2])
        pad_row = np.zeros([1, embedding_dim])
        pos_enc = np.concatenate([pad_row, pos_enc]).astype(np.float32)

        # additional single row for PAD idx
        self.pos_enc = nn.Embedding(max_seq_len + 1, embedding_dim)
        # fix positional encoding: exclude weight from grad computation
        self.pos_enc.weight = nn.Parameter(torch.from_numpy(pos_enc))
        self.pos_enc.requires_grad_(False)

    def forward(self, input_len):
        max_len = max(input_len)
        input_pos = torch.tensor(
            [list(range(1, len+1)) + [0]*(max_len-len) for len in input_len])
        input_pos = input_pos.to(self.pos_enc.weight.device)
        return self.pos_enc(input_pos)

class MultiQueryMultiHeadAttentionPooling(nn.Module):
    def __init__(
        self,
        d_model,
        head,
        query
    ):
        super().__init__()
        self.head = head
        self.proj_in = nn.Linear(d_model, d_model)
        self.query = nn.Parameter(
            torch.zeros(head, query, d_model // head)
        )
        self.proj_out = nn.Linear(d_model * 8, d_model * 2)
        self.bn = nn.BatchNorm1d(d_model * 2)
        self.drop = nn.Dropout(0.3)

    def forward(self, x: Tensor):
        # x: [B, T, C]
        B, T, C = x.shape
        x = self.proj_in(x)
        x = x.reshape(B, T, self.head, -1)
        w = torch.einsum('BTHC,HQC->BTHQ', x, self.query).softmax(dim=1)
        mean = (x.unsqueeze(3) * w.unsqueeze(4)).sum(1)
        std = (
            w.unsqueeze(4)*(x.unsqueeze(3)-mean.unsqueeze(1)).pow(2)
            ).sum(1).clamp(1e-12).sqrt()
        stats = torch.cat([mean.view(B, -1), std.view(B, -1)], dim=1)
        return self.drop(self.bn(self.proj_out(stats)))