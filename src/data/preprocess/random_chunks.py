import random
from enum import Enum

import torch
from src.data.training_batch import SpeakerClassificationDataSample
from src.data.preprocess.base import Preprocessor


class SelectionStrategy(str, Enum):
    start = "start"
    end = "end"
    random = "random"
    random_contiguous = "random_contiguous"
    contiguous = "contiguous"

class AudioChunkSelector(Preprocessor):
    def __init__(
        self,
        selection_strategy: SelectionStrategy,
        desired_chunk_length_sec: float,
        sample_rate: int = 16000,
        yield_all_contiguous: bool = False,
    ):
        """
        Randomly select a subsample of a audio tensor where the last dimension
        contains the audio observations

        :param selection_strategy: how to select the subsample
        :param desired_chunk_length_sec: the desired length of the subsample in seconds
        :param sample_rate: the sample rate of the audio
        """
        super().__init__()

        if selection_strategy == SelectionStrategy.start:
            self.fn = self._start_select
        elif selection_strategy == SelectionStrategy.end:
            self.fn = self._end_select
        elif selection_strategy == SelectionStrategy.random:
            self.fn = self._random_select
        elif selection_strategy == SelectionStrategy.random_contiguous:
            self.fn = self._random_contiguous_select
        elif selection_strategy == SelectionStrategy.contiguous:
            self.fn = self._contiguous_select
        else:
            raise ValueError(f"unknown selection strategy {selection_strategy}")

        self.chunk_size = round(sample_rate * desired_chunk_length_sec)
        self.sample_rate = sample_rate
        self.yield_all_contiguous = yield_all_contiguous

    def process(
        self, sample: SpeakerClassificationDataSample
    ) -> SpeakerClassificationDataSample:
        chunked_wavs = [c for c in self.fn(sample.network_input)]

        if len(chunked_wavs) == 1:
            sample.network_input = chunked_wavs[0]

            return sample

        elif len(chunked_wavs) > 1:
            samples = []

            for idx, selected_wav in enumerate(chunked_wavs):
                new_network_input = selected_wav

                new_sample = SpeakerClassificationDataSample(
                    key=sample.key + f"/chunk{idx}",
                    network_input=new_network_input,
                    ground_truth=sample.ground_truth,
                    domain=sample.domain
                )

                samples.append(new_sample)

            return samples

    def _start_select(self, wav_tensor: torch.Tensor):
        yield wav_tensor[..., : self.chunk_size]

    def _end_select(self, wav_tensor: torch.Tensor):
        yield wav_tensor[..., -self.chunk_size :]

    def _random_select(self, wav_tensor: torch.Tensor):
        # print(wav_tensor.shape)
        wav_tensor = self._pad_tensor(wav_tensor, self.chunk_size)
        # print(wav_tensor.shape)
        num_samples = wav_tensor.shape[-1]

        # if self.chunk_size > num_samples:
        #     yield wav_tensor[..., :]
        # else:
        start = random.randint(0, num_samples - self.chunk_size - 1)
        end = start + self.chunk_size
        # print(wav_tensor[..., start:end].shape)
        yield wav_tensor[..., start:end]

    def _random_contiguous_select(self, wav_tensor: torch.Tensor):
        num_samples = wav_tensor.shape[-1]

        num_possible_chunks = num_samples // self.chunk_size
        selected_chunk = random.randint(0, num_possible_chunks - 1)

        start = selected_chunk * self.chunk_size
        end = start + self.chunk_size

        yield wav_tensor[..., start:end]

    def _contiguous_select(self, wav_tensor: torch.Tensor):
        num_samples = wav_tensor.shape[-1]
        num_possible_chunks = num_samples // self.chunk_size

        for selected_chunk in range(num_possible_chunks):
            start = selected_chunk * self.chunk_size
            end = start + self.chunk_size

            yield wav_tensor[..., start:end]

    def _pad_tensor(self, cur_tensor, tar_length):
        # tesort [1, num_samples]
        cur_len = cur_tensor.shape[-1]
        if cur_len > tar_length:
            return cur_tensor
        else:
            mult = tar_length // cur_len + 1
            tar_tensor = torch.zeros(1, cur_len * mult)
            for i in range(mult):
                tar_tensor[0, i*cur_len:(i+1)*cur_len] = cur_tensor
            return tar_tensor
