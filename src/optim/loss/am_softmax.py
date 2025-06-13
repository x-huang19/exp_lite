from dataclasses import dataclass
from typing import Tuple
import torch.nn as nn
import torch
import torch.nn.functional as F

@dataclass
class AmSoftmaxLossConfig:
    am_embedding_dim: int = 512
    am_classes_num: Tuple[int] = (5994, )
    am_margin: float = 0.2
    am_scale: float = 32
    am_subcenter_k: int = 1
    am_intertop_k: int = 1
    am_intertop_margin: float = 0.1

class AmSoftmaxLoss(nn.Module):
    """
    An implementation of Angular Margin (AM) proposed in the following
    paper: '''Margin Matters: Towards More Discriminative Deep Neural Network
    Embeddings for Speaker Recognition''' (https://arxiv.org/abs/1906.07317)
    Arguments
    ---------
    margin : float
        The margin for cosine similiarity
    scale : float
        The scale for cosine similiarity
    Return
    ---------
    predictions : torch.Tensor
    Example
    -------
    >>> pred = AngularMargin()
    >>> outputs = torch.tensor([ [1., -1.], [-1., 1.], [0.9, 0.1], [0.1, 0.9] ])
    >>> targets = torch.tensor([ [1., 0.], [0., 1.], [ 1., 0.], [0.,  1.] ])
    >>> predictions = pred(outputs, targets)
    >>> predictions[:,0] > predictions[:,1]
    tensor([ True, False,  True, False])
    """

    def __init__(
        self,
        cfg: AmSoftmaxLossConfig
    ):
        super().__init__()
        self.margin = cfg.am_margin
        self.scale = cfg.am_scale
        self.embedding_dim = cfg.am_embedding_dim
        self.classes_num = sum(cfg.am_classes_num)
        self.subcenter_k = cfg.am_subcenter_k
        self.intertop_k = cfg.am_intertop_k
        self.intertop_m = cfg.am_intertop_margin
        self.fc_weights = torch.nn.Parameter(
            torch.FloatTensor(
                self.classes_num*cfg.am_subcenter_k, 
                cfg.am_embedding_dim
            ), 
            requires_grad=True
        )
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self, 
        embedding: torch.Tensor, 
        label: torch.Tensor):
        """Compute AM between two tensors
        Arguments
        ---------
        outputs : torch.Tensor
            The outputs of shape [N, C], cosine similarity is required.
        targets : torch.Tensor
            The targets of shape [N, C], where the margin is applied for.
        Return
        ---------
        predictions : torch.Tensor
        """
        cosine = F.linear(F.normalize(embedding), F.normalize(self.fc_weights))
        if self.subcenter_k > 1:
            cosine = cosine.reshape(-1, self.classes_num, self.subcenter_k).max(2)[0]
        
        one_hot = torch.zeros_like(cosine, device=self.fc_weights.device)
        one_hot.scatter_(1, label.view(-1, 1), 1)
        logits = cosine - self.margin * one_hot
        if self.intertop_k > 1:
            _, top_k = torch.topk(cosine, self.intertop_k)
            k_hot = torch.zeros_like(cosine, device=self.fc_weights.device)
            k_hot.scatter_(1, top_k, 1)
            logits = logits + self.intertop_m * (k_hot - one_hot).clamp(0, 1)
        logits = logits * self.scale

        loss = self.ce(logits, label)
        pred = logits.softmax(dim=1)
        return loss, pred