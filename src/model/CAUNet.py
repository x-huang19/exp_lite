"""CAU-Net论文复现 under the common v4 protocol; not the original hybrid-data system."""
from dataclasses import dataclass
from collections import OrderedDict
import torch
from torch import nn
import torch.nn.functional as F
from src.model.BiEGPGLGNetLite import BiEGPGLGNetLite
from src.module.blocks.cau_net import CAUNetwork


@dataclass
class CAUNetConfig:
    frame_num_max: int = 256
    freq_num: int = 256
    is_random_length_train: bool = False
    positive_weight: float = 4.
    dice_smoothing: float = 1.


class CAUNet(nn.Module):
    is_bi_eg_pglg_lite = True
    _as_4d = staticmethod(BiEGPGLGNetLite._as_4d)
    _crop = BiEGPGLGNetLite._crop
    _prepare_eval_input = BiEGPGLGNetLite._prepare_eval_input

    def __init__(self, cfg):
        super().__init__()
        self.network = CAUNetwork()
        get = cfg.get if isinstance(cfg, dict) else lambda k,d: getattr(cfg,k,d)
        self.frame_num_max = int(get('frame_num_max',256))
        self.freq_num = int(get('freq_num',256))
        self.is_random_length_train = bool(get('is_random_length_train',False))
        self.positive_weight = float(get('positive_weight',4.))
        self.dice_smoothing = float(get('dice_smoothing',1.))
        self.last_loss_logs = {}
        self.last_batch_diagnostics = {}

    def forward(self, x):
        x = self._as_4d(x)
        if x.shape[1] != 1:
            raise ValueError('CAU-Net consumes the same single amplitude spectrogram, without GT features')
        return {'seg': self.network(x)}

    def _loss(self, logits, label, valid):
        valid = torch.ones_like(label) if valid is None else valid
        logits, label, valid = logits.float(), label.float(), valid.float()
        bce = F.binary_cross_entropy_with_logits(logits, label, reduction='none',
                                                 pos_weight=logits.new_tensor(self.positive_weight))
        bce = (bce*valid).sum() / valid.sum().clamp_min(1)
        probability = logits.sigmoid()
        dims = (1,2,3)
        dice = 1 - (2*(probability*label*valid).sum(dims)+self.dice_smoothing) / (
            ((probability+label)*valid).sum(dims)+self.dice_smoothing)
        dice = dice.mean()
        total = bce+dice
        self.last_loss_logs = {'loss_total':total.detach(), 'loss_wbce':bce.detach(), 'loss_dice':dice.detach()}
        return total

    def forward_train(self, x, label, valid_mask=None, **kwargs):
        x,label,valid,_ = self._crop(x,label,valid_mask)
        loss = self._loss(self(x)['seg'],label,valid)
        return loss.new_zeros(()),loss

    def forward_val(self,x,label,valid_mask=None,**kwargs):
        x,label,valid = self._prepare_eval_input(x,label,valid_mask)
        logits = self(x)['seg']
        loss = self._loss(logits,label,valid)
        return loss.new_zeros(()),loss,logits.sigmoid().squeeze(1),label.squeeze(1),logits

    def forward_inference(self,x,label=None,return_features=False):
        x,label,_ = self._prepare_eval_input(x,label)
        outputs = self(x)
        result = (x.squeeze(1),outputs['seg'].sigmoid().squeeze(1),None if label is None else label.squeeze(1))
        return (*result,outputs) if return_features else result

    def forward_inference_x(self,x):
        return self.forward_inference(x)[:2]

    @staticmethod
    def build(cfg,checkpoint=None,**kwargs):
        model = CAUNet(cfg)
        if checkpoint:
            state = torch.load(checkpoint,map_location='cpu')
            state = state.get('state_dict',state)
            state = OrderedDict((k[6:] if k.startswith('model.') else k,v) for k,v in state.items())
            model.load_state_dict(state,strict=True)
        return model
