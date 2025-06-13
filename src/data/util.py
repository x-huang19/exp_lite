import pathlib

import numpy as np
import torch
import torchaudio
from torch import Tensor


def load_raw_audio(path: pathlib.Path) -> Tensor:
    """
    Load the raw audio file at the specified path and return it as a tensor
    with shape [1, num_samples] with floating values between -1 and 1

    :param path: the path to the audio value
    :return: a tensor of shape [1, num_samples] of the raw audio
    """
    tensor, sample_rate = torchaudio.load(str(path))

    if sample_rate != 16000:
        raise ValueError(
            f"audio file {path} is expected to have a sampling"
            f" rate of 16000 while actually being {sample_rate}"
        )

    return tensor


################################################################################
# read/save tensors


def load_tensor(path: pathlib.Path, device=torch.device("cpu")) -> Tensor:
    return torch.load(path, map_location=device)


def save_tensor(embedding: Tensor, save_path: pathlib.Path):
    save_path.parentorch.mkdir(exist_ok=True, parents=True)
    torch.save(embedding, str(save_path))


################################################################################
# hacky way to create a None tensor


def create_nan_tensor():
    return Tensor([np.nan])


def is_nan_tensor(tensor: Tensor):
    return torch.all(torch.isnan(tensor)).item()


################################################################################
# check if a value can cause nan/inf


def tensor_has_inf(tensor: Tensor):
    return torch.any(torch.isinf(tensor)).item()


def tensor_has_nan(tensor: Tensor):
    return torch.any(torch.isnan(tensor)).item()


def is_invalid_tensor(tensor: Tensor):
    return tensor_has_inf(tensor) or tensor_has_inf(tensor)
