import os
import torch
import soundfile
from torchaudio.transforms import MelSpectrogram, SlidingWindowCmn, FrequencyMasking, TimeMasking, Spectrogram
import numpy as np
from tqdm import *
test_wav_path = '/workplace/data/jtc_total_segment/目标_0.wav'
name = os.path.basename(test_wav_path)[:-3]

wav, sr = soundfile.read(test_wav_path)
x = torch.tensor(wav, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0)

feature = Spectrogram(
                n_fft=5000, win_length=5000, 
                hop_length=5000, window_fn=torch.hamming_window, normalized=False)

x = feature(x)
x = x[:,:,:300,:]
x = x.squeeze_(1)
x = torch.transpose(x, 1,2)
print(x.shape)
X_reshape = x.unfold(dimension=2, size=10, step=10)
print(X_reshape.shape)
x = X_reshape.reshape(-1,1,10)
print(x.shape)

x_max = torch.max(x, dim=2, keepdim=True).values
x_min = torch.min(x, dim=2, keepdim=True).values

x_norm = (x - x_min) / (x_max - x_min)

print(x_norm.shape)
x = x_norm.numpy()
total_histogram = np.zeros(10)
bins = np.arange(0.0,1.1,0.1)
for m in tqdm(range(x_norm.shape[0])):
    hist, _ = np.histogram(x.flatten(), bins=bins)
    total_histogram += hist

normalized_probabilities = total_histogram / np.sum(total_histogram)
bins = np.arange(0.0, 1.0, 0.1)
probability_dict = {f"{bins[i]:.1f}-{bins[i]+0.1:.1f}": normalized_probabilities[i] for i in range(len(normalized_probabilities))}
print(probability_dict)