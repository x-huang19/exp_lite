import dataclasses
from typing import List

import torch
import random
from torch import Tensor
from src.data.collating import collate_append_constant
from torch.utils.data._utils.collate import default_collate


################################################################################
# data sample and data batch classes
@dataclasses.dataclass
class SpecLineDataSample:
    # a unique identifier for this ground_truth and input tensor pairing
    key: str
    ground_truth: Tensor 
    network_input: Tensor

@dataclasses.dataclass
class SpecLineDataBatch:
    # the number of samples this batch contains
    batch_size: int
    keys: List[str]
    network_input: Tensor
    ground_truth: Tensor
    valid: bool = True

    def __len__(self):
        return self.batch_size

    def to(self, device: torch.device) -> "SpecLineDataBatch":
        if self.valid:
            return SpecLineDataBatch(
                self.batch_size,
                self.keys,
                self.network_input.to(device),
                self.ground_truth.to(device),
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

        return SpecLineDataBatch(
            batch_size=batch_size,
            keys=keys,
            network_input=network_input,
            ground_truth=ground_truth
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
