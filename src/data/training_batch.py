import dataclasses
from typing import List, Optional

import torch
import random
from torch import Tensor
from src.data.collating import collate_append_constant
from torch.utils.data._utils.collate import default_collate


################################################################################
# data sample and data batch classes
@dataclasses.dataclass(init=False)
class SpecLineDataSample:
    # a unique identifier for this ground_truth and input tensor pairing
    key: str
    ground_truth: Tensor 
    network_input: Tensor
    # Explicit generator provenance.  Legacy datasets omit this field and
    # receive the backwards-compatible False default.
    is_noise_only: bool = False
    # 1 for observed pixels and 0 for pixels hidden by an input augmentation.
    valid_mask: Optional[Tensor] = None
    mask_latent: Optional[Tensor] = None
    metadata: Optional[dict] = None

    def __init__(self, key=None, ground_truth=None, network_input=None,
                 is_noise_only=False, valid_mask=None, mask_latent=None,
                 metadata=None, *, spec=None, label=None):
        # ``spec``/``label`` are the new semantic names; old callers keep the
        # positional ground_truth/network_input contract.
        if label is not None and ground_truth is None:
            ground_truth = label
        if spec is not None and network_input is None:
            network_input = spec
        if ground_truth is None or network_input is None:
            raise TypeError("SpecLineDataSample needs spec/label or network_input/ground_truth")
        self.key = key
        self.ground_truth = ground_truth
        self.network_input = network_input
        self.is_noise_only = bool(is_noise_only)
        self.valid_mask = valid_mask
        self.mask_latent = mask_latent if isinstance(mask_latent, Tensor) else ground_truth.clone()
        self.metadata = metadata

    @property
    def spec(self) -> Tensor:
        return self.network_input

    @property
    def label(self) -> Tensor:
        return self.ground_truth

    @property
    def mask_obs(self) -> Tensor:
        return self.ground_truth

@dataclasses.dataclass
class SpecLineDataBatch:
    # the number of samples this batch contains
    batch_size: int
    keys: List[str]
    network_input: Tensor
    ground_truth: Tensor
    valid: bool = True
    is_noise_only: Optional[Tensor] = None
    valid_mask: Optional[Tensor] = None
    mask_latent: Optional[Tensor] = None
    metadata: Optional[List[dict]] = None

    def __len__(self):
        return self.batch_size

    @property
    def spec(self) -> Tensor:
        return self.network_input

    @property
    def label(self) -> Tensor:
        return self.ground_truth

    @property
    def mask_obs(self) -> Tensor:
        return self.ground_truth

    def pin_memory(self) -> "SpecLineDataBatch":
        if not self.valid:
            return self
        return dataclasses.replace(self, **{
            name: value.pin_memory()
            for name in ("network_input", "ground_truth", "is_noise_only", "valid_mask", "mask_latent")
            if isinstance(value := getattr(self, name), Tensor)
        })

    def to(self, device: torch.device) -> "SpecLineDataBatch":
        if self.valid:
            non_blocking = self.network_input.is_pinned()
            def move(value):
                return value.to(device, non_blocking=non_blocking) if isinstance(value, Tensor) else value
            return SpecLineDataBatch(
                self.batch_size,
                self.keys,
                move(self.network_input),
                move(self.ground_truth),
                self.valid,
                move(self.is_noise_only),
                move(self.valid_mask),
                move(self.mask_latent),
                self.metadata,
            )
        else:
            return self

    @staticmethod
    def default_collate_fn(
        lst: List[SpecLineDataSample],
    ) -> "SpecLineDataBatch":
        batch_size = len(lst)
        keys = default_collate([sample.key for sample in lst])
        network_input = default_collate([sample.network_input for sample in lst])
        ground_truth = default_collate([sample.ground_truth for sample in lst])
        is_noise_only = default_collate([
            bool(getattr(sample, "is_noise_only", False)) for sample in lst
        ]).to(dtype=torch.bool)
        valid_mask = default_collate([
            sample.valid_mask if isinstance(sample.valid_mask, Tensor)
            else torch.ones_like(sample.ground_truth, dtype=torch.float32)
            for sample in lst
        ]).to(dtype=torch.float32)
        mask_latent = default_collate([
            sample.mask_latent if isinstance(sample.mask_latent, Tensor)
            else sample.ground_truth.clone()
            for sample in lst
        ]).to(dtype=torch.float32)
        metadata = [sample.metadata or {} for sample in lst]

        return SpecLineDataBatch(
            batch_size=batch_size,
            keys=keys,
            network_input=network_input,
            ground_truth=ground_truth,
            is_noise_only=is_noise_only,
            valid_mask=valid_mask,
            mask_latent=mask_latent,
            metadata=metadata,
        )
    
@dataclasses.dataclass
class SpecLinePairDataSample:
    key: str
    pos_input: Tensor
    pos_label: Tensor
    neg_input: Tensor
    neg_label: Tensor
    pos_valid_mask: Optional[Tensor] = None
    neg_valid_mask: Optional[Tensor] = None

@dataclasses.dataclass
class SpecLinePairDataBatch:
    batch_size: int
    keys: List[str]
    pos_input: Tensor
    pos_label: Tensor
    neg_input: Tensor
    neg_label: Tensor
    valid: bool = True
    pos_valid_mask: Optional[Tensor] = None
    neg_valid_mask: Optional[Tensor] = None

    def __len__(self):
        return self.batch_size

    def to(self, device: torch.device) -> "SpecLinePairDataBatch":
        if self.valid:
            return SpecLinePairDataBatch(
                self.batch_size,
                self.keys,
                self.pos_input.to(device),
                self.pos_label.to(device),
                self.neg_input.to(device),
                self.neg_label.to(device),
                self.valid,
                self.pos_valid_mask.to(device) if isinstance(self.pos_valid_mask, Tensor) else self.pos_valid_mask,
                self.neg_valid_mask.to(device) if isinstance(self.neg_valid_mask, Tensor) else self.neg_valid_mask,
            )
        else:
            return self

    @staticmethod
    def default_collate_fn(
        lst: List[SpecLinePairDataSample],
    ) -> "SpecLinePairDataBatch":
        batch_size = len(lst)
        keys = default_collate([sample.key for sample in lst])
        pos_input = default_collate([sample.pos_input for sample in lst])
        pos_label = default_collate([sample.pos_label for sample in lst])
        neg_input = default_collate([sample.neg_input for sample in lst])
        neg_label = default_collate([sample.neg_label for sample in lst])
        pos_valid_mask = default_collate([
            sample.pos_valid_mask if isinstance(sample.pos_valid_mask, Tensor)
            else torch.ones_like(sample.pos_label, dtype=torch.float32)
            for sample in lst
        ]).to(dtype=torch.float32)
        neg_valid_mask = default_collate([
            sample.neg_valid_mask if isinstance(sample.neg_valid_mask, Tensor)
            else torch.ones_like(sample.neg_label, dtype=torch.float32)
            for sample in lst
        ]).to(dtype=torch.float32)

        return SpecLinePairDataBatch(
            batch_size=batch_size,
            keys=keys,
            pos_input=pos_input,
            pos_label=pos_label,
            neg_input=neg_input,
            neg_label=neg_label,
            pos_valid_mask=pos_valid_mask,
            neg_valid_mask=neg_valid_mask,
        )


@dataclasses.dataclass
class SpeakerClassificationDataSample:
    # a unique identifier for this ground_truth and input tensor pairing
    key: str

    # integer value for class of sample
    ground_truth: int

    # tensor of floats with shape depending on the particular task
    # shape is most likely [NUM_FRAMES, NUM_FEATURES]
    network_input: Tensor

    ori_input: Tensor = None

    domain: str = None

@dataclasses.dataclass
class SpeakerClassificationDataBatch:
    # the number of samples this batch contains
    batch_size: int

    # list of strings with length BATCH_SIZE where each index matches
    # a unique identifier to the ground_truth or input tensor at the
    # particular batch dimension
    keys: List[str]

    # tensor of floats with shape [BATCH_SIZE, NUM_FRAMES, NUM_FEATURES]
    network_input: Tensor

    # tensor of integers with shape [BATCH_SIZE]
    ground_truth: Tensor

    ori_input: Tensor

    domains: List[str]

    valid: bool = True

    def __len__(self):
        return self.batch_size

    def to(self, device: torch.device) -> "SpeakerClassificationDataBatch":
        if self.valid:
            return SpeakerClassificationDataBatch(
                self.batch_size,
                self.keys,
                self.network_input.to(device),
                self.ground_truth.to(device),
                self.ori_input.to(device),
                self.domains
            )
        else:
            return self

    @staticmethod
    def default_collate_fn(
        lst: List[SpeakerClassificationDataSample],
    ) -> "SpeakerClassificationDataBatch":
        batch_size = len(lst)
        keys = default_collate([sample.key for sample in lst])
        network_input = default_collate([sample.network_input for sample in lst])
        # ground_truth = t.squeeze(
        #     default_collate([sample.ground_truth for sample in lst])
        # )
        ground_truth = default_collate([sample.ground_truth for sample in lst])
        ori_input = default_collate([sample.ori_input for sample in lst])
        domains = default_collate([sample.domain for sample in lst])

        return SpeakerClassificationDataBatch(
            batch_size=batch_size,
            keys=keys,
            network_input=network_input,
            ground_truth=ground_truth,
            ori_input=ori_input,
            domains=domains
        )

    @staticmethod
    def pad_right_collate_fn(
        lst: List[SpeakerClassificationDataSample],
    ) -> "SpeakerClassificationDataBatch":
        batch_size = len(lst)
        keys = default_collate([sample.key for sample in lst])
        network_input = collate_append_constant(
            [sample.network_input for sample in lst], frame_dim=0, feature_dim=1
        )
        ori_input = collate_append_constant(
            [sample.ori_input for sample in lst], frame_dim=0, feature_dim=1
        )
        # ground_truth = t.squeeze(
        #     default_collate([sample.ground_truth for sample in lst])
        # )
        ground_truth = default_collate([sample.ground_truth for sample in lst])
        domains = default_collate([sample.domain for sample in lst])

        return SpeakerClassificationDataBatch(
            batch_size=batch_size,
            keys=keys,
            network_input=network_input,
            ground_truth=ground_truth,
            ori_input=ori_input,
            domains=domains
        )

    @staticmethod
    def multiaug_collate_fn(
        lst: List[List[SpeakerClassificationDataSample]],
    ) -> "SpeakerClassificationDataBatch":
        datalist = []
        for sub in lst:
            datalist += sub
        return SpeakerClassificationDataBatch.pad_right_collate_fn(datalist)
