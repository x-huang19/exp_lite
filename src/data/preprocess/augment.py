import os
import glob
import random
from abc import abstractmethod
from typing import List, Tuple, Optional

import numpy as np
# import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as F_ta
import soundfile
from torch import Tensor
from scipy.signal import convolve
import torchaudio
from torchaudio.transforms import Vol, Fade, TimeStretch
from src.data.training_batch import SpeakerClassificationDataSample
from src.data.preprocess.base import Preprocessor
# from speechbrain.lobes.augment import EnvCorrupt, TimeDomainSpecAugment
# from speechbrain.processing.speech_augmentation import (AddNoise, DropFreq,
#                                                         AddReverb, DropChunk,
#                                                         SpeedPerturb)


class AugmentWrapper:
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def process(self, x: Tensor) -> Tensor:
        pass

# class Augmenter(Preprocessor):
#     def __init__(
#         self,
#         augmenters: List[AugmentWrapper],
#         weights: List[int],
#         aug_type: str = 'parallel'
#     ):
#         self.augmenters = augmenters
#         self.weights = weights
#         assert len(self.augmenters) == len(self.weights)
#         self.aug_type = aug_type
#         self.aug_id = 0

#     def process(
#         self, sample: SpeakerClassificationDataSample
#     ) -> SpeakerClassificationDataSample:
#         if self.aug_type == 'parallel':
#             augmenter = random.choices(self.augmenters, self.weights, k=1)[0]
#             sample = self._augment_one(sample, augmenter)
#         elif self.aug_type == 'serial':
#             for idx, augmenter in enumerate(self.augmenters):
#                 if random.uniform(0, 1) <= self.weights[idx]:
#                     sample = self._augment_one(sample, augmenter)
#         elif self.aug_type == 'parallel_cat':
#             t = []
#             for augmenter in self.augmenters:
#                 t.append(self._augment_one(sample, augmenter))
#             sample = t
#         elif self.aug_type == 'aug_embedding':
#             augmenter = self.augmenters[self.aug_id]
#             sample = self._augment_one(sample, augmenter)
#             self.aug_id = (self.aug_id + 1) % len(self.augmenters)
#         return sample

#     def _augment_one(
#         self, 
#         sample: SpeakerClassificationDataSample,
#         augmenter: AugmentWrapper
#     ) -> SpeakerClassificationDataSample:
#         network_input = augmenter.process(sample.network_input)
#         return SpeakerClassificationDataSample(
#             key=sample.key + f"/{augmenter.name}",
#             network_input=network_input,
#             ground_truth=sample.ground_truth,
#             ori_input=sample.ori_input,
#             domain=sample.domain
#         )

#     def process_wav(self, wav):
#         if self.aug_type == 'parallel':
#             augmenter = random.choices(self.augmenters, self.weights, k=1)[0]
#             wav = augmenter.process(wav)
#         elif self.aug_type == 'serial':
#             for idx, augmenter in enumerate(self.augmenters):
#                 if random.uniform(0, 1) <= self.weights[idx]:
#                     wav = augmenter.process(wav)
#         elif self.aug_type == 'parallel_cat':
#             t = []
#             for augmenter in self.augmenters:
#                 t.append(augmenter.process(wav))
#             wav = t
#         elif self.aug_type == 'aug_embedding':
#             augmenter = self.augmenters[self.aug_id]
#             wav = augmenter.process(wav)
#             self.aug_id = (self.aug_id + 1) % len(self.augmenters)
#         return wav

# #############################
# class AugmentAddNothing(AugmentWrapper):
#     def __init__(self, name: str):
#         super().__init__(name)
    
#     def process(self, x: Tensor) -> Tensor:
#         return x

# class AugmentResample(AugmentWrapper):
#     def __init__(
#         self, 
#         name: str,
#         ori_freq: int,
#         dst_freq: int
#     ):
#         super().__init__(name)
#         self.proc = lambda x: F_ta.resample(x, ori_freq, dst_freq)
    
#     def process(self, x: Tensor) -> Tensor:
#         return self.proc(x)

# #############################
# # add noise
# class AugmentAddNoise(AugmentWrapper):
#     def __init__(
#         self, 
#         name,
#         csv_file=None, 
#         csv_keys=None, 
#         sorting='random', 
#         num_workers=0, 
#         snr_low=0, 
#         snr_high=0, 
#         pad_noise=False, 
#         mix_prob=1.0, 
#         start_index=None, 
#         normalize=False, 
#         replacements={},
#         sample_rate=16000
#     ):
#         super().__init__(name)
#         self.proc = AddNoise(
#             csv_file=csv_file, 
#             csv_keys=csv_keys, 
#             sorting=sorting, 
#             num_workers=num_workers, 
#             snr_low=snr_low, 
#             snr_high=snr_high, 
#             pad_noise=pad_noise, 
#             mix_prob=mix_prob, 
#             start_index=start_index, 
#             normalize=normalize, 
#             replacements=replacements,
#             noise_sample_rate=sample_rate,
#             clean_sample_rate=sample_rate
#         )
    
#     def process(self, x: Tensor) -> Tensor:
#         return self.proc(x, torch.ones(1))
 
# ###################
# # add reverb
# class AugmentAddReverb(AugmentWrapper):
#     def __init__(
#         self, 
#         name,
#         csv_file, 
#         sorting='random', 
#         reverb_prob=1.0, 
#         rir_scale_factor=1.0, 
#         replacements={},
#         sample_rate=16000
#     ):
#         super().__init__(name)
#         self.proc = AddReverb(
#             csv_file=csv_file,
#             sorting=sorting,
#             reverb_prob=reverb_prob,
#             rir_scale_factor=rir_scale_factor,
#             replacements=replacements,
#             reverb_sample_rate=sample_rate,
#             clean_sample_rate=sample_rate
#         )
    
#     def process(self, x: Tensor) -> Tensor:
#         return self.proc(x, torch.ones(1))

# #################################
# # drop chunk
# class AugmentDropChunk(AugmentWrapper):
#     def __init__(
#         self,
#         name,
#         drop_length_low=100, 
#         drop_length_high=1000, 
#         drop_count_low=1, 
#         drop_count_high=10, 
#         drop_start=0, 
#         drop_end=None, 
#         drop_prob=1, 
#         noise_factor=0.0
#     ):
#         super().__init__(name)
#         self.proc = DropChunk(
#             drop_length_low=drop_length_low,
#             drop_length_high=drop_length_high,
#             drop_count_low=drop_count_low,
#             drop_count_high=drop_count_high,
#             drop_start=drop_start,
#             drop_end=drop_end,
#             drop_prob=drop_prob,
#             noise_factor=noise_factor
#         )
    
#     def process(self, x: Tensor) -> Tensor:
#         return self.proc(x, torch.ones(1))

# #####################################
# # drop frequency
# class AugmentDropFrequency(AugmentWrapper):
#     def __init__(
#         self,
#         name,
#         drop_freq_low=1e-14, 
#         drop_freq_high=1, 
#         drop_count_low=1, 
#         drop_count_high=2, 
#         drop_width=0.05, 
#         drop_prob=1
#     ):
#         super().__init__(name)
#         self.proc = DropFreq(
#             drop_freq_low=drop_freq_low,
#             drop_freq_high=drop_freq_high,
#             drop_count_low=drop_count_low,
#             drop_count_high=drop_count_high,
#             drop_width=drop_width,
#             drop_prob=drop_prob
#         )
    
#     def process(self, x: Tensor) -> Tensor:
#         return self.proc(x)

# #######################################
# # change speed
# class AugmentChangeSpeed(AugmentWrapper):
#     def __init__(
#         self, 
#         name: str,
#         ori_freq: int=16000,
#         speeds: List[int] = [95, 100, 105],
#         perturb_prob: float=1.0
#     ):
#         super().__init__(name)
#         self.proc = SpeedPerturb(
#             orig_freq=ori_freq,
#             speeds=speeds,
#             perturb_prob=perturb_prob
#         )
    
#     def process(self, x: Tensor) -> Tensor:
#         T = x.shape[1]
#         x = self.proc(x)
#         if x.shape[1] > T:
#             x = x[:, 0 : T]
#         else:
#             zero_sig = torch.zeros(1, T)
#             zero_sig[:, 0 : x.shape[1]] = x
#             x = zero_sig
#         return x

# #######################################
# # reverse speech
# class AugmentReverseSpeech(AugmentWrapper):
#     def __init__(
#         self, 
#         name
#     ):
#         super().__init__(name)
    
#     def process(self, x: Tensor) -> Tensor:
#         return x.flip(1)

# #######################################
# class AugmentChangeVolume(AugmentWrapper):
#     def __init__(
#         self, 
#         name: str,
#         vol_range: Tuple[float],
#         gain_type: Optional[str] = None
#     ):
#         super().__init__(name)
#         self.vol_range = vol_range
#         self.gain_type = gain_type
    
#     def process(self, x: Tensor) -> Tensor:
#         vol = random.uniform(*self.vol_range)
#         return Vol(vol, self.gain_type)(x)

# class AugmentFade(AugmentWrapper):
#     def __init__(
#         self, 
#         name: str,
#         prop_range: Tuple[float]
#     ):
#         super().__init__(name)
#         self.prop_range = prop_range

#     def process(self, x: Tensor) -> Tensor:
#         L = x.shape[-1]
#         fade_in = int(L * random.uniform(*self.prop_range))
#         fade_out = L - fade_in
#         return Fade(fade_in, fade_out)(x)


# # # TimeDomainSpecAugment
# # class AugmentTimeDomainSpecAug(AugmentWrapper):
# #     def __init__(
# #         self,
# #         name: str,
# #         perturb_prob=1.0,
# #         drop_freq_prob=1.0,
# #         drop_chunk_prob=1.0,
# #         speeds=[95, 100, 105],
# #         sample_rate=16000,
# #         drop_freq_count_low=0,
# #         drop_freq_count_high=3,
# #         drop_chunk_count_low=0,
# #         drop_chunk_count_high=5,
# #         drop_chunk_length_low=1000,
# #         drop_chunk_length_high=2000,
# #         drop_chunk_noise_factor=0,
# #     ):
# #         super().__init__(name)
# #         self.proc = TimeDomainSpecAugment(
# #             perturb_prob=perturb_prob,
# #             drop_freq_prob=drop_freq_prob,
# #             drop_chunk_prob=drop_chunk_prob,
# #             speeds=speeds,
# #             sample_rate=sample_rate,
# #             drop_freq_count_low=drop_freq_count_low,
# #             drop_freq_count_high=drop_freq_count_high,
# #             drop_chunk_count_low=drop_chunk_count_low,
# #             drop_chunk_count_high=drop_chunk_count_high,
# #             drop_chunk_length_low=drop_chunk_length_low,
# #             drop_chunk_length_high=drop_chunk_length_high,
# #             drop_chunk_noise_factor=drop_chunk_noise_factor,
# #         )
    
# #     def process(self, x: Tensor) -> Tensor:
# #         T = x.shape[1]
# #         x = self.proc(x, torch.ones(1))
# #         if x.shape[1] > T:
# #             x = x[:, 0 : T]
# #         else:
# #             zero_sig = torch.zeros(1, T)
# #             zero_sig[:, 0 : x.shape[1]] = x
# #             x = zero_sig
# #         return x

# # # EnvCorrupt
# # class AugmentEnvCorrupt(AugmentWrapper):
# #     def __init__(
# #         self, 
# #         name: str,
# #         reverb_prob=1.0,
# #         babble_prob=1.0,
# #         noise_prob=1.0,
# #         openrir_folder=None,
# #         openrir_max_noise_len=None,
# #         reverb_csv=None,
# #         noise_csv=None,
# #         noise_num_workers=0,
# #         babble_speaker_count=0,
# #         babble_snr_low=0,
# #         babble_snr_high=0,
# #         noise_snr_low=0,
# #         noise_snr_high=0,
# #         rir_scale_factor=1.0
# #     ):
# #         super().__init__(name)
# #         self.proc = EnvCorrupt(
# #             reverb_prob=reverb_prob,
# #             babble_prob=babble_prob,
# #             noise_prob=noise_prob,
# #             openrir_folder=openrir_folder,
# #             openrir_max_noise_len=openrir_max_noise_len,
# #             reverb_csv=reverb_csv,
# #             noise_csv=noise_csv,
# #             noise_num_workers=noise_num_workers,
# #             babble_speaker_count=babble_speaker_count,
# #             babble_snr_low=babble_snr_low,
# #             babble_snr_high=babble_snr_high,
# #             noise_snr_low=noise_snr_low,
# #             noise_snr_high=noise_snr_high,
# #             rir_scale_factor=rir_scale_factor
# #         )
    
# #     def process(self, x: Tensor) -> Tensor:
# #         return self.proc(x, torch.ones(1))

# # class AddReverb2(nn.Module):
# #     def __init__(
# #         self, 
# #         rirs_csv, 
# #         scale,
# #         prob: float = 1
# #     ):
# #         super().__init__()
# #         self.rirs_csv = pandas.read_csv(rirs_csv)
# #         self.scale = scale
# #         self.prob = prob
    
# #     def forward(self, wav, *args, **kwargs):
# #         if random.random() < self.prob:
# #             rirs = self.rirs_csv.sample()
# #             rirs_wav, _ = torchaudio.load(rirs['wav'].item())
# #             scale = random.uniform(*self.scale)
# #             if scale != 1:
# #                 rirs_wav = F.interpolate(
# #                     rirs_wav.unsqueeze_(0),
# #                     scale_factor=scale,
# #                     mode='linear',
# #                     align_corners=False
# #                 ).squeeze_(0)
# #             wav = F.pad(wav, (rirs_wav.shape[1]-1, 0))
# #             return F.conv1d(wav[None, ...], rirs_wav[None, ...])[0]

# class AugmentRandomKaldi(AugmentWrapper):
#     def __init__(
#         self, 
#         name: str,
#         noise_csv: str, 
#         music_csv: str, 
#         speech_csv: str, 
#         rirs_csv: str,
#         noise_snr: Tuple[int] = (5, 10),
#         music_snr: Tuple[int] = (5, 10),
#         speech_snr: Tuple[int] = (5, 15)
#     ):
#         super().__init__(name)
#         self.musan = [
#             AddNoise(
#                 noise_csv, snr_low=noise_snr[0], 
#                 snr_high=noise_snr[1], pad_noise=True),
#             AddNoise(
#                 music_csv, snr_low=music_snr[0], 
#                 snr_high=music_snr[1], pad_noise=True),
#             AddNoise(
#                 speech_csv, snr_low=speech_snr[0], 
#                 snr_high=speech_snr[1], pad_noise=True),
#             AddReverb(rirs_csv)
#         ]
    
#     def process(self, x: Tensor) -> Tensor:
#         proc = random.choice(self.musan)
#         return proc(x, torch.ones(1))

# # https://github.com/theolepage/sslsv/blob/main/sslsv/data/AudioAugmentation.py
# class AudioAugmentation(AugmentWrapper):
#     def __init__(
#         self, 
#         name,
#         rirs_path,
#         musan_path,
#         musan_noise_snr,
#         musan_music_snr,
#         musan_speech_snr,
#     ):
#         self.name = name
#         self.musan_noise_snr = musan_noise_snr
#         self.musan_music_snr = musan_music_snr
#         self.musan_speech_snr = musan_speech_snr

#         self.rir_path = os.path.join(rirs_path, '*/*/*.wav')
#         self.rir_files = glob.glob(self.rir_path)

#         self.musan_files = {}
#         self.musan_path = os.path.join(musan_path, '*/*/*.wav')
#         for file in glob.glob(self.musan_path):
#             category = file.split(os.sep)[-3]
#             if not category in self.musan_files:
#                 self.musan_files[category] = []
#             self.musan_files[category].append(file)

#     def load_audio(self, path, frame_length, num_frames=1, min_length=None):
#         audio, sr = soundfile.read(path)

#         # Pad signal if it is shorter than min_length
#         if min_length is None: min_length = frame_length
#         if min_length and len(audio) < min_length:
#             audio = np.pad(audio, (0, min_length - len(audio) + 1), 'wrap')

#         # Load entire audio data if frame_length is not specified
#         if frame_length is None: frame_length = len(audio)

#         # Determine frames start indices
#         idx = []
#         if num_frames == 1:
#             idx = [np.random.randint(0, len(audio) - frame_length + 1)]
#         else:
#             idx = np.linspace(0, len(audio) - frame_length, num=num_frames)

#         # Extract frames
#         data = [audio[int(i):int(i)+frame_length] for i in idx]
#         data = np.stack(data, axis=0).astype(np.float32)

#         return data # (num_frames, T)

#     def reverberate(self, audio):
#         rir_file = random.choice(self.rir_files)

#         rir, fs = soundfile.read(rir_file)
#         rir = rir.reshape((1, -1)).astype(np.float32)
#         rir = rir / np.sqrt(np.sum(rir ** 2))
        
#         return convolve(audio, rir, mode='full')[:, :audio.shape[1]]

#     def get_noise_snr(self, category):
#         min_, max_ = self.musan_noise_snr # category == 'noise'
#         if category == 'speech':
#             min_, max_ = self.musan_speech_snr
#         elif category == 'music':
#             min_, max_ = self.musan_music_snr
#         return random.uniform(min_, max_)

#     def add_noise(self, audio, category):
#         noise_file = random.choice(self.musan_files[category])
#         noise = self.load_audio(noise_file, audio.shape[1])
        
#         # Determine noise scale factor according to desired SNR
#         clean_db = 10 * np.log10(np.mean(audio ** 2) + 1e-4) 
#         noise_db = 10 * np.log10(np.mean(noise[0] ** 2) + 1e-4) 
#         noise_snr = self.get_noise_snr(category)
#         noise_scale = np.sqrt(10 ** ((clean_db - noise_db - noise_snr) / 10))

#         return noise * noise_scale + audio

#     def process(self, audio: Tensor):
#         audio = audio.numpy()
#         transform_type = random.randint(0, 2)
#         if transform_type == 0:
#             audio = self.add_noise(audio, 'music')
#         elif transform_type == 1:
#             audio = self.add_noise(audio, 'speech')
#         elif transform_type == 2:
#             audio = self.add_noise(audio, 'noise')
#         audio = self.reverberate(audio)
#         # audio = torch.from_numpy(audio)
#         return torch.from_numpy(audio)
