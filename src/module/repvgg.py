from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from src.module.layer import AttentiveStatPool, ChannelWiseCorrelationPooling, FlattenLayer, MultiQueryMultiHeadAttentionPooling, TransposeLayer


class SEBlock(nn.Module):

    def __init__(self, input_channels, internal_neurons):
        super(SEBlock, self).__init__()
        self.down = nn.Conv2d(in_channels=input_channels, out_channels=internal_neurons, kernel_size=1, stride=1, bias=True)
        self.up = nn.Conv2d(in_channels=internal_neurons, out_channels=input_channels, kernel_size=1, stride=1, bias=True)
        self.input_channels = input_channels

    def forward(self, inputs):
        x = F.avg_pool2d(inputs, kernel_size=inputs.size(3))
        x = self.down(x)
        x = F.relu(x)
        x = self.up(x)
        x = torch.sigmoid(x)
        x = x.view(-1, self.input_channels, 1, 1)
        return inputs * x

def conv_bn(in_channels, out_channels, kernel_size, stride, padding, groups=1):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                                  kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False))
    result.add_module('bn', nn.BatchNorm2d(num_features=out_channels))
    return result

def conv_bn_relu(in_channels, out_channels, kernel_size, stride, padding, groups=1):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                                  kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False))
    result.add_module('bn', nn.BatchNorm2d(num_features=out_channels))
    result.add_module('relu', nn.ReLU())
    return result

class RepVggBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, padding_mode='zeros', deploy=False, use_se=False):
        super(RepVggBlock, self).__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels

        assert kernel_size == 3
        assert padding == 1

        padding_11 = padding - kernel_size // 2

        self.nonlinearity = nn.ReLU()

        if use_se:
            self.se = SEBlock(out_channels, internal_neurons=out_channels // 16)
        else:
            self.se = nn.Identity()

        if deploy:
            self.rbr_reparam = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                      padding=padding, dilation=dilation, groups=groups, bias=True, padding_mode=padding_mode)

        else:
            self.rbr_identity = nn.BatchNorm2d(num_features=in_channels) if out_channels == in_channels and stride == 1 else None
            self.rbr_dense = conv_bn(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups)
            self.rbr_1x1 = conv_bn(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride, padding=padding_11, groups=groups)
            # print('RepVgg Block, identity = ', self.rbr_identity)


    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if hasattr(self, 'rbr_reparam'):
            return self.nonlinearity(self.se(self.rbr_reparam(inputs)))

        if self.rbr_identity is None:
            id_out = 0
        else:
            id_out = self.rbr_identity(inputs)

        return self.nonlinearity(self.se(self.rbr_dense(inputs) + self.rbr_1x1(inputs) + id_out))


    #   Optional. This improves the accuracy and facilitates quantization.
    #   1.  Cancel the original weight decay on rbr_dense.conv.weight and rbr_1x1.conv.weight.
    #   2.  Use like this.
    #       loss = criterion(....)
    #       for every RepVggBlock blk:
    #           loss += weight_decay_coefficient * 0.5 * blk.get_cust_L2()
    #       optimizer.zero_grad()
    #       loss.backward()
    def get_custom_L2(self):
        K3 = self.rbr_dense.conv.weight
        K1 = self.rbr_1x1.conv.weight
        t3 = (self.rbr_dense.bn.weight / ((self.rbr_dense.bn.running_var + self.rbr_dense.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
        t1 = (self.rbr_1x1.bn.weight / ((self.rbr_1x1.bn.running_var + self.rbr_1x1.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()

        l2_loss_circle = (K3 ** 2).sum() - (K3[:, :, 1:2, 1:2] ** 2).sum()      # The L2 loss of the "circle" of weights in 3x3 kernel. Use regular L2 on them.
        eq_kernel = K3[:, :, 1:2, 1:2] * t3 + K1 * t1                           # The equivalent resultant central point of 3x3 kernel.
        l2_loss_eq_kernel = (eq_kernel ** 2 / (t3 ** 2 + t1 ** 2)).sum()        # Normalize for an L2 coefficient comparable to regular L2.
        return l2_loss_eq_kernel + l2_loss_circle



#   This func derives the equivalent kernel and bias in a DIFFERENTIABLE way.
#   You can get the equivalent kernel and bias at any time and do whatever you want,
    #   for example, apply some penalties or constraints during training, just like you do to the other models.
#   May be useful for quantization or pruning.
    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.rbr_dense)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        kernelid, biasid = self._fuse_bn_tensor(self.rbr_identity)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1,1,1,1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        else:
            assert isinstance(branch, nn.BatchNorm2d)
            if not hasattr(self, 'id_tensor'):
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(in_channels=self.rbr_dense.conv.in_channels, out_channels=self.rbr_dense.conv.out_channels,
                                     kernel_size=self.rbr_dense.conv.kernel_size, stride=self.rbr_dense.conv.stride,
                                     padding=self.rbr_dense.conv.padding, dilation=self.rbr_dense.conv.dilation, groups=self.rbr_dense.conv.groups, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__('rbr_dense')
        self.__delattr__('rbr_1x1')
        if hasattr(self, 'rbr_identity'):
            self.__delattr__('rbr_identity')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True

@dataclass
class RepVggModuleConfig:
    repvgg_version: str = 'base'
    repvgg_input_channel: int = 1
    repvgg_base_channel: int = 64
    repvgg_n_mels: int = 80
    repvgg_embedding_dim: int = 512
    repvgg_deploy: bool = False
    repvgg_num_blocks: Tuple[int] = (2, 4, 14, 1)
    repvgg_width_multiplier: Tuple[float] = (0.75, 0.75, 0.75, 2.5)
    repvgg_override_groups_map: Optional[Dict] = None
    repvgg_use_se: bool = False
    repvgg_pooling: str = 'ASP'

class RepVggModule(nn.Module):
    def __init__(
        self, 
        cfg: RepVggModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        assert len(cfg.repvgg_width_multiplier) == 4

        self.deploy = cfg.repvgg_deploy
        self.override_groups_map = cfg.repvgg_override_groups_map or dict()
        self.use_se = cfg.repvgg_use_se
        self.bc = cfg.repvgg_base_channel

        assert 0 not in self.override_groups_map

        self.in_planes = min(32, int(self.bc * cfg.repvgg_width_multiplier[0]))

        self.stage0 = RepVggBlock(in_channels=cfg.repvgg_input_channel, out_channels=self.in_planes, kernel_size=3, stride=1, padding=1, deploy=self.deploy, use_se=self.use_se)
        self.cur_layer_idx = 1
        self.stage1 = self._make_stage(int(self.bc * cfg.repvgg_width_multiplier[0]), cfg.repvgg_num_blocks[0], stride=1)
        self.stage2 = self._make_stage(int(self.bc*2 * cfg.repvgg_width_multiplier[1]), cfg.repvgg_num_blocks[1], stride=2)
        self.stage3 = self._make_stage(int(self.bc*4 * cfg.repvgg_width_multiplier[2]), cfg.repvgg_num_blocks[2], stride=2)
        self.stage4 = self._make_stage(int(self.bc*8 * cfg.repvgg_width_multiplier[3]), cfg.repvgg_num_blocks[3], stride=2)
        self.pooling, out_dim = self._get_pooling()
        self.linear = nn.Linear(out_dim, cfg.repvgg_embedding_dim)

    def _get_pooling(self):
        out_mel = self.cfg.repvgg_n_mels // 8
        out_channel = int(self.bc*8 * self.cfg.repvgg_width_multiplier[3])
        block_out_dim = out_mel * out_channel
        if self.cfg.repvgg_pooling == 'ASP':
            pooling = nn.Sequential(
                FlattenLayer(1, 2),
                AttentiveStatPool(block_out_dim)
            )
            out_dim = block_out_dim * 2
        elif self.cfg.repvgg_pooling == 'MQMHA':
            pooling = nn.Sequential(
                TransposeLayer(1, 2),
                MultiQueryMultiHeadAttentionPooling(block_out_dim, 16, 4))
            out_dim = block_out_dim * 8
        elif self.cfg.repvgg_pooling == 'CWC':
            pooling = nn.Sequential(
                ChannelWiseCorrelationPooling(out_channel, 64, out_mel),
                FlattenLayer(1, -1)
            )
            out_dim = int((out_mel//2) * 64 * (64-1)/2)
        else:
            raise ValueError(f'invalid pooling: {self.cfg.resnet_pooling}')
        return pooling, out_dim  

    def _make_stage(self, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        blocks = []
        for stride in strides:
            cur_groups = self.override_groups_map.get(self.cur_layer_idx, 1)
            blocks.append(RepVggBlock(in_channels=self.in_planes, out_channels=planes, kernel_size=3,
                                      stride=stride, padding=1, groups=cur_groups, deploy=self.deploy, use_se=self.use_se))
            self.in_planes = planes
            self.cur_layer_idx += 1
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor):
        x = self.stage0(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pooling(x)
        embedding = self.linear(x)
        return embedding

    def switch_to_deploy(self):
        for i, module in enumerate(self.modules()):
            if i == 0:
                continue
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()

class RepVggplusBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, padding_mode='zeros',
                 deploy=False,
                 use_post_se=False):
        super(RepVggplusBlock, self).__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels

        assert kernel_size == 3
        assert padding == 1

        self.nonlinearity = nn.ReLU()

        if use_post_se:
            self.post_se = SEBlock(out_channels, internal_neurons=out_channels // 4)
        else:
            self.post_se = nn.Identity()

        if deploy:
            self.rbr_reparam = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                      padding=padding, dilation=dilation, groups=groups, bias=True, padding_mode=padding_mode)
        else:
            if out_channels == in_channels and stride == 1:
                self.rbr_identity = nn.BatchNorm2d(num_features=out_channels)
            else:
                self.rbr_identity = None
            self.rbr_dense = conv_bn(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups)
            padding_11 = padding - kernel_size // 2
            self.rbr_1x1 = conv_bn(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride, padding=padding_11, groups=groups)

    def forward(self, x, L2):

        if self.deploy:
            return self.post_se(self.nonlinearity(self.rbr_reparam(x))), None

        if self.rbr_identity is None:
            id_out = 0
        else:
            id_out = self.rbr_identity(x)
        out = self.rbr_dense(x) + self.rbr_1x1(x) + id_out
        out = self.post_se(self.nonlinearity(out))

        #   Custom L2
        t3 = (self.rbr_dense.bn.weight / ((self.rbr_dense.bn.running_var + self.rbr_dense.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
        t1 = (self.rbr_1x1.bn.weight / ((self.rbr_1x1.bn.running_var + self.rbr_1x1.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
        K3 = self.rbr_dense.conv.weight
        K1 = self.rbr_1x1.conv.weight

        l2_loss_circle = (K3 ** 2).sum() - (K3[:, :, 1:2, 1:2] ** 2).sum()
        eq_kernel = K3[:,:,1:2,1:2] * t3 + K1 * t1
        l2_loss_eq_kernel = (eq_kernel ** 2 / (t3 ** 2 + t1 ** 2)).sum()

        return out, L2 + l2_loss_circle + l2_loss_eq_kernel


    #   This func derives the equivalent kernel and bias in a DIFFERENTIABLE way.
    #   You can get the equivalent kernel and bias at any time and do whatever you want,
    #   for example, apply some penalties or constraints during training, just like you do to the other models.
    #   May be useful for quantization or pruning.
    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.rbr_dense)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        kernelid, biasid = self._fuse_bn_tensor(self.rbr_identity)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            #   For the 1x1 or 3x3 branch
            kernel, running_mean, running_var, gamma, beta, eps = branch.conv.weight, branch.bn.running_mean, branch.bn.running_var, branch.bn.weight, branch.bn.bias, branch.bn.eps
        else:
            #   For the identity branch
            assert isinstance(branch, nn.BatchNorm2d)
            if not hasattr(self, 'id_tensor'):
                #   Construct and store the identity kernel in case it is used multiple times
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel, running_mean, running_var, gamma, beta, eps = self.id_tensor, branch.running_mean, branch.running_var, branch.weight, branch.bias, branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(in_channels=self.rbr_dense.conv.in_channels,
                                     out_channels=self.rbr_dense.conv.out_channels,
                                     kernel_size=self.rbr_dense.conv.kernel_size, stride=self.rbr_dense.conv.stride,
                                     padding=self.rbr_dense.conv.padding, dilation=self.rbr_dense.conv.dilation,
                                     groups=self.rbr_dense.conv.groups, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        self.__delattr__('rbr_dense')
        self.__delattr__('rbr_1x1')
        if hasattr(self, 'rbr_identity'):
            self.__delattr__('rbr_identity')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True

class RepVggplusStage(nn.Module):
    def __init__(self, in_planes, planes, num_blocks, stride, use_checkpoint, use_post_se=False, deploy=False):
        super().__init__()
        strides = [stride] + [1] * (num_blocks - 1)
        blocks = []
        self.in_planes = in_planes
        for stride in strides:
            cur_groups = 1
            blocks.append(RepVggplusBlock(in_channels=self.in_planes, out_channels=planes, kernel_size=3,
                                      stride=stride, padding=1, groups=cur_groups, deploy=deploy, use_post_se=use_post_se))
            self.in_planes = planes
        self.blocks = nn.ModuleList(blocks)
        self.use_checkpoint = use_checkpoint

    def forward(self, x, L2):
        for block in self.blocks:
            if self.use_checkpoint:
                x, L2 = checkpoint.checkpoint(block, x, L2)
            else:
                x, L2 = block(x, L2)
        return x, L2

class RepVggPlusModule(nn.Module):
    def __init__(
        self,
        cfg: RepVggModuleConfig
    ):
        super().__init__()

        self.deploy = cfg.repvgg_deploy
        self.override_groups_map = cfg.repvgg_override_groups_map or dict()
        self.use_post_se = cfg.repvgg_use_se
        self.use_checkpoint = False
        self.embedding_dim = cfg.repvgg_embedding_dim
        self.nonlinear = 'relu'

        self.in_planes = min(64, int(64 * cfg.repvgg_width_multiplier[0]))
        self.stage0 = RepVggplusBlock(in_channels=1, out_channels=self.in_planes, kernel_size=3, stride=2, padding=1, deploy=self.deploy, use_post_se=cfg.repvgg_use_se)
        self.cur_layer_idx = 1
        self.stage1 = RepVggplusStage(self.in_planes, int(64 * cfg.repvgg_width_multiplier[0]), cfg.repvgg_num_blocks[0], stride=2, use_checkpoint=self.use_checkpoint, use_post_se=cfg.repvgg_use_se, deploy=cfg.repvgg_deploy)
        self.stage2 = RepVggplusStage(int(64 * cfg.repvgg_width_multiplier[0]), int(128 * cfg.repvgg_width_multiplier[1]), cfg.repvgg_num_blocks[1], stride=2, use_checkpoint=self.use_checkpoint, use_post_se=cfg.repvgg_use_se, deploy=cfg.repvgg_deploy)
        #   split stage3 so that we can insert an auxiliary classifier
        self.stage3_first = RepVggplusStage(int(128 * cfg.repvgg_width_multiplier[1]), int(256 * cfg.repvgg_width_multiplier[2]), cfg.repvgg_num_blocks[2] // 2, stride=2, use_checkpoint=self.use_checkpoint, use_post_se=cfg.repvgg_use_se, deploy=cfg.repvgg_deploy)
        self.stage3_second = RepVggplusStage(int(256 * cfg.repvgg_width_multiplier[2]), int(256 * cfg.repvgg_width_multiplier[2]), cfg.repvgg_num_blocks[2] // 2, stride=1, use_checkpoint=self.use_checkpoint, use_post_se=cfg.repvgg_use_se, deploy=cfg.repvgg_deploy)
        self.stage4 = RepVggplusStage(int(256 * cfg.repvgg_width_multiplier[2]), int(512 * cfg.repvgg_width_multiplier[3]), cfg.repvgg_num_blocks[3], stride=2, use_checkpoint=self.use_checkpoint, use_post_se=cfg.repvgg_use_se, deploy=cfg.repvgg_deploy)
        outmap_size = cfg.repvgg_n_mels / 8
        self.pooling = ChannelWiseCorrelationPooling(
            int(512 * cfg.repvgg_width_multiplier[3]), 64, outmap_size)
        out_dim = int(int(outmap_size/2) * 64 * (64-1)/2)
        self.linear = nn.Linear(out_dim, cfg.repvgg_embedding_dim)
        #   aux classifiers

    def forward(self, x: torch.Tensor):
        if self.deploy:
            out, _ = self.stage0(x, L2=None)
            out, _ = self.stage1(out, L2=None)
            out, _ = self.stage2(out, L2=None)
            out, _ = self.stage3_first(out, L2=None)
            out, _ = self.stage3_second(out, L2=None)
            out, _ = self.stage4(out, L2=None)
            y = self.pooling(out)
            y = y.flatten(dim=1)
            y = self.linear(y)
            return y

        else:
            out, L2 = self.stage0(x, L2=0.0)
            out, L2 = self.stage1(out, L2=L2)
            out, L2 = self.stage2(out, L2=L2)
            out, L2 = self.stage3_first(out, L2=L2)
            out, L2 = self.stage3_second(out, L2=L2)
            out, L2 = self.stage4(out, L2=L2)
            y = self.pooling(out)
            y = y.flatten(dim=1)
            y = self.linear(y)
            return {
                'main': y,
                'L2': L2
            }

    def deploy(self):
        for m in self.modules():
            if hasattr(m, 'switch_to_deploy'):
                m.switch_to_deploy()
            if hasattr(m, 'use_checkpoint'):
                m.use_checkpoint = False        #   Disable checkpoint. I am not sure whether using checkpoint slows down inference.
        if hasattr(self, 'stage1_aux'):
            self.__delattr__('stage1_aux')
        if hasattr(self, 'stage2_aux'):
            self.__delattr__('stage2_aux')
        if hasattr(self, 'stage3_first_aux'):
            self.__delattr__('stage3_first_aux')
        self.deploy = True

optional_groupwise_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26]
g2_map = {l: 2 for l in optional_groupwise_layers}
g4_map = {l: 4 for l in optional_groupwise_layers}
RepVgg_config_map = {
    # version: (version, num_blocks, width_multiplier, override_groups_map, use_se)
    'a0': ['base', [2, 4, 14, 1], [0.75, 0.75, 0.75, 2.5], None, False],
    'a1': ['base', [2, 4, 14, 1], [1, 1, 1, 2.5], None, False],
    'a2': ['base', [2, 4, 14, 1], [1.5, 1.5, 1.5, 2.75], None, False],
    'b0': ['base', [4, 6, 16, 1], [1, 1, 1, 2.5], None, False],
    'b1': ['base', [4, 6, 16, 1], [2, 2, 2, 4], None, False],
    'b1g2': ['base', [4, 6, 16, 1], [2, 2, 2, 4], g2_map, False],
    'b1g4': ['base', [4, 6, 16, 1], [2, 2, 2, 4], g4_map, False],
    'b2': ['base', [4, 6, 16, 1], [2.5, 2.5, 2.5, 5], None, False],
    'b2g2': ['base', [4, 6, 16, 1], [2.5, 2.5, 2.5, 5], g2_map, False],
    'b2g4': ['base', [4, 6, 16, 1], [2.5, 2.5, 2.5, 5], g4_map, False],
    'b3': ['base', [4, 6, 16, 1], [3, 3, 3, 5], None, False],
    'b3g2': ['base', [4, 6, 16, 1], [3, 3, 3, 5], g2_map, False],
    'b3g4': ['base', [4, 6, 16, 1], [3, 3, 3, 5], g4_map, False],
    'd2se': ['base', [8, 14, 24, 1], [2.5, 2.5, 2.5, 5], None, True]
}

def get_repvgg(cfg):
    repvgg_cfg = RepVgg_config_map[cfg.repvgg_config]
    cfg.repvgg_version = repvgg_cfg[0]
    cfg.repvgg_num_blocks = repvgg_cfg[1]
    cfg.repvgg_width_multiplier = repvgg_cfg[2]
    cfg.repvgg_override_groups_map = repvgg_cfg[3]
    cfg.repvgg_use_se = repvgg_cfg[4]
    if cfg.repvgg_version == 'base':
        return RepVggModule(cfg)
    elif cfg.repvgg_version == 'plus':
        return RepVggPlusModule(cfg)
    else:
        raise ValueError(f'invalid repvgg version: {cfg.repvgg_version}')