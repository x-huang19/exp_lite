import argparse
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from scipy.signal import butter, filtfilt


def extract_spectrogram(y: np.ndarray, sr: int) -> np.ndarray:
    y = torch.from_numpy(y).view(1, -1)
    stft_power_log = torchaudio.compliance.kaldi.spectrogram(
        y,
        sample_frequency=sr,
        frame_length=1000,
        frame_shift=1000,
        round_to_power_of_two=False,
        preemphasis_coefficient=0.0,
        remove_dc_offset=False,
        dither=0.0,
        raw_energy=True,
        energy_floor=0.0,
        window_type="hanning",
    )
    stft_power = torch.exp(stft_power_log)
    stft = torch.sqrt(stft_power).numpy()
    return stft


def generate_amp_weights(total_lines: int) -> List[float]:
    if total_lines <= 2:
        return [round(random.uniform(0.5, 1), 2) for _ in range(total_lines)]

    all_indices = list(range(total_lines))
    num_weak_lines = 1
    weak_indices = random.sample(all_indices, num_weak_lines)
    available_for_strong = [i for i in all_indices if i not in weak_indices]
    strong_index = random.choice(available_for_strong)

    amp_weights = []
    for i in range(total_lines):
        if i in weak_indices:
            amp_weights.append(0.25)
        elif i == strong_index:
            amp_weights.append(1.0)
        else:
            weight = round(random.uniform(0.6, 1), 2)
            amp_weights.append(weight)
    return amp_weights


def add_noise_jtc(Sxx: np.ndarray, snr_db: float, n_frames: int, jtc_noise: np.ndarray):
    noise_spec = jtc_noise
    T_noise, _ = noise_spec.shape
    frame_start = random.randint(0, T_noise - n_frames)
    sel_noise = noise_spec[frame_start:frame_start + n_frames, :]

    power_noise = np.sum(np.square(sel_noise))
    power_signal = np.sum(np.square(Sxx))
    target_power_signal = power_noise * 10 ** (snr_db / 10.0)
    scaling_factor = np.sqrt(target_power_signal / power_signal)

    return Sxx * scaling_factor + sel_noise, sel_noise


def snr_db_to_power_ratio(snr_db: float) -> float:
    return 10 ** (snr_db / 10.0)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float32) ** 2) + 1e-8))


def piecewise_gain(n: int, fs: int,
                   seg_len_range: Tuple[float, float],
                   gain_range: Tuple[float, float],
                   rng: np.random.Generator) -> np.ndarray:
    a = np.ones(n, dtype=np.float32)
    i = 0
    while i < n:
        seg_len = int(rng.uniform(*seg_len_range) * fs)
        seg_len = max(seg_len, 1)
        g = rng.uniform(*gain_range)
        a[i:i + seg_len] *= g
        i += seg_len
    return a


def random_gaps_mask(n: int, fs: int,
                     num_gaps_range: Tuple[int, int],
                     gap_dur_range: Tuple[float, float],
                     rng: np.random.Generator) -> np.ndarray:
    m = np.ones(n, dtype=np.float32)
    num_gaps = rng.integers(num_gaps_range[0], num_gaps_range[1] + 1)
    for _ in range(num_gaps):
        gap_len = int(rng.uniform(*gap_dur_range) * fs)
        if gap_len <= 0 or gap_len >= n:
            continue
        start = rng.integers(0, n - gap_len)
        m[start:start + gap_len] = 0.0
    return m


def random_gaps_mask_frames(n_frames: int,
                            num_gaps_range: Tuple[int, int],
                            gap_len_range: Tuple[int, int],
                            rng: np.random.Generator) -> np.ndarray:
    m = np.ones(n_frames, dtype=np.float32)
    num_gaps = int(rng.integers(num_gaps_range[0], num_gaps_range[1] + 1))
    for _ in range(num_gaps):
        gap_len = int(rng.integers(gap_len_range[0], gap_len_range[1] + 1))
        if gap_len <= 0 or gap_len >= n_frames:
            continue
        start = int(rng.integers(0, n_frames - gap_len))
        m[start:start + gap_len] = 0.0
    return m


def smooth_fade(n: int, fs: int, fade_in_s: float, fade_out_s: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    fi = int(fade_in_s * fs)
    fo = int(fade_out_s * fs)
    if fi > 1:
        env[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    if fo > 1:
        env[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    return env


def bandpass_filter(x: np.ndarray, fs: int, f1: float, f2: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    f1c = max(f1 / nyq, 1e-6)
    f2c = min(f2 / nyq, 0.999999)
    if f2c <= f1c:
        return x.astype(np.float32)
    b, a = butter(order, [f1c, f2c], btype="bandpass")
    return filtfilt(b, a, x).astype(np.float32)


def build_intermittency_env(n_frames: int,
                            block_size: Tuple[int, int],
                            on_prob: float,
                            on_variation: Tuple[float, float],
                            off_scale: float,
                            rng: np.random.Generator) -> np.ndarray:
    env = np.ones(n_frames, dtype=np.float32)
    frame_idx = 0
    while frame_idx < n_frames:
        is_on = rng.random() < on_prob
        block_length = int(rng.integers(block_size[0], block_size[1] + 1))
        end_idx = min(frame_idx + block_length, n_frames)
        if is_on:
            segment_variation = rng.uniform(on_variation[0], on_variation[1])
            env[frame_idx:end_idx] *= segment_variation
        else:
            env[frame_idx:end_idx] *= off_scale
        frame_idx = end_idx
    return env


def fm_random_walk_frames(n_frames: int, f0: float,
                          f_low: float, f_high: float,
                          step_std_hz: float,
                          rng: np.random.Generator) -> np.ndarray:
    f_seq = np.zeros(n_frames, dtype=np.float32)
    f_cur = float(np.clip(f0, f_low, f_high))
    for i in range(n_frames):
        if i > 0:
            f_cur += rng.normal(0.0, step_std_hz)
            if f_cur < f_low:
                f_cur = f_low + (f_low - f_cur)
            if f_cur > f_high:
                f_cur = f_high - (f_cur - f_high)
        f_seq[i] = f_cur
    return f_seq


def add_blob_with_hidden_lines(
    S: np.ndarray,
    label: np.ndarray,
    fs: int,
    n_freq: int,
    duration_frames_range: Tuple[int, int] = (30, 90),
    f_center_range: Optional[Tuple[float, float]] = None,
    bandwidth_range: Tuple[int, int] = (10, 20),
    k_lines_choices: Tuple[int, ...] = (2, 3, 4),
    blob_noise_snr_db: Tuple[float, float] = (8.0, 16.0),
    line_db_relative_to_blob: Tuple[float, float] = (-16.0, -6.0),
    min_sep_hz: float = 2.0,
    base_env_seg_len_range: Tuple[float, float] = (0.2, 1.0),
    base_env_gain_range: Tuple[float, float] = (0.6, 1.4),
    base_gaps_num_range: Tuple[int, int] = (0, 2),
    base_gaps_dur_range: Tuple[float, float] = (0.05, 0.15),
    line_block_size: Tuple[int, int] = (2, 6),
    line_on_prob: float = 0.7,
    line_on_variation: Tuple[float, float] = (0.5, 1.3),
    line_off_scale: float = 0.2,
    line_gaps_num_range: Tuple[int, int] = (1, 4),
    line_gaps_len_range: Tuple[int, int] = (1, 6),
    fm_step_std_hz: Tuple[float, float] = (0.05, 0.35),
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    M, T = S.shape

    min_frames = max(1, int(duration_frames_range[0]))
    max_frames = min(M, int(duration_frames_range[1]))
    if max_frames < min_frames:
        max_frames = min_frames
    duration_frames = int(rng.integers(min_frames, max_frames + 1))
    start_frame = int(rng.integers(0, M - duration_frames + 1))
    end_frame = start_frame + duration_frames

    if f_center_range is None:
        f_center_range = (10.0, float(n_freq - 10))
    f_center_low = max(10.0, float(f_center_range[0]))
    f_center_high = min(float(n_freq - 10), float(f_center_range[1]))
    if f_center_high <= f_center_low:
        f_center_high = f_center_low + 1.0
    f_center = float(rng.uniform(f_center_low, f_center_high))
    bandwidth_hz = float(rng.integers(bandwidth_range[0], bandwidth_range[1] + 1))

    f1 = float(np.clip(f_center - bandwidth_hz / 2, 1.0, fs / 2 - 2.0))
    f2 = float(np.clip(f_center + bandwidth_hz / 2, f1 + 1.0, fs / 2 - 1.0))

    x_flat = S.reshape(-1)
    start_idx = start_frame * T
    end_idx = end_frame * T
    local_bg = x_flat[start_idx:end_idx].astype(np.float32)
    bg_power = float(np.mean(local_bg ** 2))
    snr_db = float(rng.uniform(blob_noise_snr_db[0], blob_noise_snr_db[1]))
    target_blob_power = bg_power * snr_db_to_power_ratio(snr_db)
    target_blob_rms = float(np.sqrt(target_blob_power))

    w = rng.standard_normal(end_idx - start_idx).astype(np.float32)
    w_bp = bandpass_filter(w, fs, f1, f2, order=4)
    w_bp *= target_blob_rms / (rms(w_bp) + 1e-8)

    base_env = piecewise_gain(
        end_idx - start_idx,
        fs,
        seg_len_range=base_env_seg_len_range,
        gain_range=base_env_gain_range,
        rng=rng,
    )
    base_env *= random_gaps_mask(
        end_idx - start_idx,
        fs,
        num_gaps_range=base_gaps_num_range,
        gap_dur_range=base_gaps_dur_range,
        rng=rng,
    )
    base_env *= smooth_fade(end_idx - start_idx, fs, 0.03, 0.03)
    pedestal = w_bp * base_env

    S[start_frame:end_frame] += pedestal.reshape(duration_frames, T)

    K_lines = int(max(2, rng.choice(k_lines_choices)))
    lines_freqs: List[float] = []
    tries = 0
    while len(lines_freqs) < K_lines and tries < 400:
        f_try = float(rng.uniform(f1 + 0.8, f2 - 0.8))
        if all(abs(f_try - ff) >= min_sep_hz for ff in lines_freqs):
            lines_freqs.append(f_try)
        tries += 1
    if len(lines_freqs) < K_lines:
        lines_freqs = list(np.linspace(f1 + 1.0, f2 - 1.0, K_lines).astype(float))

    t_frame = np.arange(T, dtype=np.float32) / fs
    a_blob = np.zeros((M, K_lines), dtype=np.float32)

    for line_idx, f0 in enumerate(lines_freqs):
        env_frames = build_intermittency_env(
            duration_frames,
            block_size=line_block_size,
            on_prob=line_on_prob,
            on_variation=line_on_variation,
            off_scale=line_off_scale,
            rng=rng,
        )
        env_frames *= random_gaps_mask_frames(
            duration_frames,
            num_gaps_range=line_gaps_num_range,
            gap_len_range=line_gaps_len_range,
            rng=rng,
        )

        step_std = float(rng.uniform(fm_step_std_hz[0], fm_step_std_hz[1]))
        f_seq = fm_random_walk_frames(duration_frames, f0, f1, f2, step_std, rng)

        line_signal = np.zeros(duration_frames * T, dtype=np.float32)
        for i in range(duration_frames):
            amp = float(env_frames[i])
            if amp == 0.0:
                continue
            phase = float(rng.uniform(0, 2 * np.pi))
            line_signal[i * T:(i + 1) * T] = amp * np.cos(2 * np.pi * f_seq[i] * t_frame + phase)

        rel_db = float(rng.uniform(line_db_relative_to_blob[0], line_db_relative_to_blob[1]))
        target_line_power = target_blob_power * snr_db_to_power_ratio(rel_db)
        target_line_rms = float(np.sqrt(target_line_power))
        line_rms = rms(line_signal)
        if line_rms < 1e-8:
            continue
        scale = target_line_rms / line_rms
        line_signal *= scale

        S[start_frame:end_frame] += line_signal.reshape(duration_frames, T)
        a_blob[start_frame:end_frame, line_idx] = env_frames * scale

        for i in range(duration_frames):
            if env_frames[i] == 0.0:
                continue
            bin_idx = int(np.floor(f_seq[i]))
            if bin_idx < 0:
                continue
            if bin_idx >= n_freq:
                bin_idx = n_freq - 1
            label[start_frame + i, bin_idx] = 1

    meta = {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "f_band": (f1, f2),
        "f_center": float(f_center),
        "bandwidth_hz": float(bandwidth_hz),
        "K_lines": int(K_lines),
        "line_freqs": [float(v) for v in lines_freqs],
        "blob_noise_snr_db": float(snr_db),
    }

    return S, label, meta, a_blob


def generate_spec(
    snr: int = -10,
    num_lines_type: str = "S",
    intermittency: bool = True,
    freq_shift: bool = True,
    group: bool = True,
    strong_weak: bool = True,
    block_size: List[int] = [2, 5],
    intermittency_on_prob: float = 0.7,
    intermittency_on_variation: List[float] = [0.7, 1.3],
    intermittency_offscale: float = 0.2,
    jitter_prob: float = 0.05,
    jitter_range: int = 2,
    n_freq: int = 256,
    n_frames: int = 150,
    res: int = 1,
    noise_type: str = "white",
    jtc_noise: Optional[np.ndarray] = None,
    add_blob: bool = True,
    blob_duration_frames_range: Tuple[int, int] = (30, 90),
    blob_bandwidth_range: Tuple[int, int] = (10, 20),
    blob_k_lines_choices: Tuple[int, ...] = (2, 3, 4),
    blob_noise_snr_db: Tuple[float, float] = (8.0, 16.0),
    line_db_relative_to_blob: Tuple[float, float] = (-16.0, -6.0),
    blob_seed: Optional[int] = None,
    return_meta: bool = False,
):
    M = n_frames
    fs = 2000
    T = fs * res

    if num_lines_type == "S":
        num_lines_conf = {1: random.randint(1, 4), 2: random.randint(1, 2), 5: 0}
    else:
        num_lines_conf = {1: random.randint(4, 6), 2: random.randint(1, 3), 5: 0}

    freq_intervals_conf = {}
    total_freq_intervals = []
    freq_list = {}
    for line_type in num_lines_conf.keys():
        freq_intervals = []
        freq_lists = []
        while len(freq_intervals) < num_lines_conf[line_type]:
            start_freq = random.randint(10, n_freq - 5)
            end_freq = start_freq + 5
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break
            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                freq_intervals.append((start_freq, end_freq))
                if line_type == 1 or line_type == 5:
                    freq_lists.append(round(random.uniform(start_freq, end_freq), 1))

        freq_intervals_conf[line_type] = freq_intervals
        freq_list[line_type] = freq_lists

    if group:
        nums_group = random.randint(2, 4)
        while True:
            start_freq = random.randint(10, n_freq - 5)
            end_freq = start_freq + nums_group * 3
            overlap = False
            for s, e in total_freq_intervals:
                if not (end_freq < s or start_freq > e):
                    overlap = True
                    break

            if not overlap:
                total_freq_intervals.append((start_freq, end_freq))
                temp_freq_list = random.sample(list(range(start_freq, end_freq + 1, 3)), nums_group)
                for cell in temp_freq_list:
                    freq_list[1].append(cell)
                break

    freqs = {t: [] for t in [1, 2, 3, 4, 5]}
    freq_list_type1 = freq_list[1]
    for f in freq_list_type1:
        freqs[1].append((np.full(M, f), np.full(M, f)))

    k2 = num_lines_conf.get(2)
    for k in range(k2):
        freq_start, freq_end = freq_intervals_conf[2][k]
        f_start = np.random.uniform(freq_start, freq_end)
        f_end = np.random.uniform(freq_start, min(freq_end, freq_start + 4))
        freqs[2].append((np.linspace(f_start, f_end, M), np.linspace(f_start, f_end, M)))

    freq_dict = freqs
    all_freqs = []
    for type_key in sorted(freq_dict.keys()):
        all_freqs.extend(freq_dict[type_key])
    K = len(all_freqs)

    total_lines = sum([len(v) for v in freq_list.values()]) + num_lines_conf[2]
    if strong_weak:
        base_amps = generate_amp_weights(total_lines)
    else:
        base_amps = [round(random.uniform(0.5, 1), 2) for _ in range(total_lines)]

    t = np.arange(T)
    an = np.tile(base_amps, (M, 1)).astype(np.float32)

    if intermittency:
        for k in range(K):
            frame_idx = 0
            while frame_idx < M:
                is_on = np.random.random() < intermittency_on_prob
                block_length = random.randint(block_size[0], block_size[1] + 1)
                end_idx = min(frame_idx + block_length, M)

                if is_on:
                    segment_variation = np.random.uniform(
                        intermittency_on_variation[0], intermittency_on_variation[1]
                    )
                    an[frame_idx:end_idx, k] *= segment_variation
                else:
                    an[frame_idx:end_idx, k] *= intermittency_offscale
                frame_idx = end_idx

    a = np.maximum(an, 0.0)
    phi = np.random.uniform(0, 2 * np.pi, size=(M, K))

    S = np.zeros((M, T), dtype=np.float32)
    label = np.zeros((M, n_freq), dtype=np.float32)
    for m in range(M):
        for k in range(K):
            total_length = 0
            for freq_type in range(1, 6):
                if k < total_length + len(freq_dict[freq_type]):
                    idx = k - total_length
                    f_total, label_total = freq_dict[freq_type][idx]
                    f = f_total[m]
                    if freq_shift:
                        if random.random() < jitter_prob:
                            f += np.random.uniform(-jitter_range, jitter_range)
                    label_m = label_total[m]
                    break
                total_length += len(freq_dict[freq_type])
            tempf = int(np.floor(label_m)) if np.floor(label_m) < n_freq else n_freq - 1
            label[m, tempf] = 1 if a[m, k] else 0
            S[m] += a[m, k] * np.cos(2 * np.pi * f * t / fs + phi[m, k])

    blob_meta = None
    a_blob = None
    if add_blob:
        S, label, blob_meta, a_blob = add_blob_with_hidden_lines(
            S,
            label,
            fs=fs,
            n_freq=n_freq,
            duration_frames_range=blob_duration_frames_range,
            bandwidth_range=blob_bandwidth_range,
            k_lines_choices=blob_k_lines_choices,
            blob_noise_snr_db=blob_noise_snr_db,
            line_db_relative_to_blob=line_db_relative_to_blob,
            seed=blob_seed,
        )

    if noise_type != "white":
        S = S.reshape(-1)
        Sxx = extract_spectrogram(S, fs)
        Sxx = Sxx[:n_frames, :n_freq]
        Sxx_cropped, _ = add_noise_jtc(Sxx, snr, n_frames, jtc_noise)
    else:
        a_for_snr = a if a_blob is None else np.concatenate([a, a_blob], axis=1)
        signal_power = np.mean(a_for_snr ** 2 / 2)
        snr_linear = 10 ** (snr / 10)
        noise_var = signal_power / snr_linear
        noise = np.random.normal(0, np.sqrt(noise_var), S.shape)
        S += noise.astype(np.float32)
        S = S.reshape(-1)
        Sxx = extract_spectrogram(S, fs)
        Sxx_cropped = Sxx[:n_frames, :n_freq]

    if return_meta:
        meta = {"blob": blob_meta}
        return Sxx_cropped, label, meta
    return Sxx_cropped, label


def _parse_range_pair(text: str, cast=float) -> Tuple:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("range must be two comma-separated values")
    return cast(parts[0]), cast(parts[1])


def _parse_int_list(text: str) -> Tuple[int, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("list must contain at least one integer")
    return tuple(int(p) for p in parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch generate simulated spectrograms (time x freq) with blob-with-hidden-lines."
    )
    # Core generation
    parser.add_argument("--num-samples", type=int, default=1, help="Number of samples to generate.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed for reproducibility.")
    parser.add_argument("--out-dir", type=str, default="blob_gen_out", help="Output directory for images/data.")
    parser.add_argument("--save-npz", action="store_true", help="Save spec/label/meta into .npz.")
    parser.add_argument("--no-blob", action="store_true", help="Disable blob-with-hidden-lines injection.")

    # Spec config (mirrors generate_spec defaults)
    # snr: additive white noise SNR in dB, defined as 10*log10(signal_power/noise_power).
    parser.add_argument("--snr", type=int, default=-10, help="Additive noise SNR in dB (power ratio).")
    parser.add_argument("--num-lines-type", type=str, default="S", choices=["S", "L"],
                        help="Line density: S=small, L=large.")
    parser.add_argument("--no-intermittency", action="store_true", help="Disable amplitude intermittency.")
    parser.add_argument("--no-freq-shift", action="store_true", help="Disable per-frame frequency jitter.")
    parser.add_argument("--no-group", action="store_true", help="Disable grouped lines.")
    parser.add_argument("--no-strong-weak", action="store_true", help="Disable strong/weak line weights.")

    parser.add_argument("--block-size", type=lambda s: _parse_range_pair(s, int), default=(2, 5),
                        help="Intermittency block size range in frames, e.g. '2,5'.")
    parser.add_argument("--intermittency-on-prob", type=float, default=0.7,
                        help="Probability a block is 'on'.")
    parser.add_argument("--intermittency-on-variation", type=lambda s: _parse_range_pair(s, float),
                        default=(0.7, 1.3), help="On-block amplitude multiplier range, e.g. '0.7,1.3'.")
    parser.add_argument("--intermittency-offscale", type=float, default=0.2,
                        help="Off-block amplitude scale.")
    parser.add_argument("--jitter-prob", type=float, default=0.05, help="Per-frame jitter probability.")
    parser.add_argument("--jitter-range", type=int, default=2, help="Jitter range in Hz.")
    parser.add_argument("--n-freq", type=int, default=256, help="Number of frequency bins.")
    parser.add_argument("--n-frames", type=int, default=150, help="Number of time frames.")
    parser.add_argument("--res", type=int, default=1, help="Seconds per frame (frame length).")
    parser.add_argument("--noise-type", type=str, default="white", choices=["white", "jtc"],
                        help="Noise type. 'white' uses Gaussian; 'jtc' uses provided noise spec.")
    parser.add_argument("--jtc-noise-npz", type=str, default="",
                        help="Path to .npz containing 'noise' array for jtc noise type.")

    # Blob config (added logic from temp.py, applied in spec_augment-like generator)
    # duration_frames_range: blob duration range in frames.
    # bandwidth_range: blob band width in Hz.
    # k_lines_choices: number of hidden lines inside blob band.
    # blob_noise_snr_db: blob pedestal SNR (power ratio) relative to local background.
    # line_db_relative_to_blob: line power (dB) relative to blob pedestal power.
    parser.add_argument("--blob-duration-frames", type=lambda s: _parse_range_pair(s, int),
                        default=(30, 90), help="Blob duration range in frames, e.g. '30,90'.")
    parser.add_argument("--blob-bandwidth", type=lambda s: _parse_range_pair(s, int),
                        default=(10, 20), help="Blob bandwidth range in Hz, e.g. '10,20'.")
    parser.add_argument("--blob-k-lines", type=_parse_int_list, default=(2, 3, 4),
                        help="Hidden line counts, e.g. '2,3,4'.")
    parser.add_argument("--blob-noise-snr", type=lambda s: _parse_range_pair(s, float),
                        default=(8.0, 16.0), help="Blob pedestal SNR in dB (power ratio).")
    parser.add_argument("--line-db-relative", type=lambda s: _parse_range_pair(s, float),
                        default=(-16.0, -6.0), help="Line power vs blob in dB, e.g. '-16,-6'.")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    jtc_noise = None
    if args.noise_type == "jtc":
        if not args.jtc_noise_npz:
            raise ValueError("noise-type=jtc requires --jtc-noise-npz with 'noise' array.")
        noise_data = np.load(args.jtc_noise_npz)
        if "noise" not in noise_data:
            raise ValueError("jtc noise npz must contain key 'noise'.")
        jtc_noise = noise_data["noise"]

    import matplotlib.pyplot as plt

    for i in range(args.num_samples):
        seed_i = int(rng.integers(0, 2 ** 31 - 1))
        spec, label, meta = generate_spec(
            snr=args.snr,
            num_lines_type=args.num_lines_type,
            intermittency=not args.no_intermittency,
            freq_shift=not args.no_freq_shift,
            group=not args.no_group,
            strong_weak=not args.no_strong_weak,
            block_size=list(args.block_size),
            intermittency_on_prob=args.intermittency_on_prob,
            intermittency_on_variation=list(args.intermittency_on_variation),
            intermittency_offscale=args.intermittency_offscale,
            jitter_prob=args.jitter_prob,
            jitter_range=args.jitter_range,
            n_freq=args.n_freq,
            n_frames=args.n_frames,
            res=args.res,
            noise_type=args.noise_type,
            jtc_noise=jtc_noise,
            add_blob=not args.no_blob,
            blob_duration_frames_range=tuple(args.blob_duration_frames),
            blob_bandwidth_range=tuple(args.blob_bandwidth),
            blob_k_lines_choices=tuple(args.blob_k_lines),
            blob_noise_snr_db=tuple(args.blob_noise_snr),
            line_db_relative_to_blob=tuple(args.line_db_relative),
            blob_seed=seed_i,
            return_meta=True,
        )

        fig_path = os.path.join(args.out_dir, f"spec_{i:04d}.png")
        plt.figure(figsize=(6, 6))
        # spec is [time, freq]; x=frequency, y=time
        plt.imshow(spec, origin="lower", aspect="auto", cmap="viridis")
        plt.xlabel("Frequency Bin")
        plt.ylabel("Time Frame")
        plt.title(f"Simulated Spectrogram #{i}")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()

        if args.save_npz:
            npz_path = os.path.join(args.out_dir, f"sample_{i:04d}.npz")
            np.savez_compressed(npz_path, spec=spec, label=label, meta=meta)


if __name__ == "__main__":
    main()
