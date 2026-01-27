import argparse
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import random
from typing import Tuple, Optional
import torch
import torchaudio
from tqdm import tqdm

from src.data.preprocess.spec_augment import SpectralFlipAugment, SpectralTimeMaskingAugment


def extract_spectrogram(y, sr):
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


def generate_amp_weights(total_lines: int) -> list[float]:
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


def add_noise_jtc(Sxx, snr, n_frames, jtc_noise, frame_start=None):
    noise_spec = jtc_noise
    T_noise, F_noise = noise_spec.shape
    if frame_start is None:
        frame_start = random.randint(0, T_noise - n_frames)
    sel_noise = noise_spec[frame_start:frame_start + n_frames, :]
    power_noise = np.sum(np.square(sel_noise))
    power_signal = np.sum(np.square(Sxx))
    target_power_signal = power_noise * 10 ** (snr / 10.0)
    scaling_factor = np.sqrt(target_power_signal / power_signal)
    return Sxx * scaling_factor + sel_noise, sel_noise, frame_start


def generate_spec(
    snr: int = -10,
    num_lines_type: str = "S",
    intermittency: bool = True,
    freq_shift: bool = True,
    group: bool = True,
    strong_weak: bool = True,
    block_size: list = [2, 5],
    intermittency_on_prob: float = 0.7,
    intermittency_on_variation: list = [0.7, 1.3],
    intermittency_offscale: float = 0.2,
    jitter_prob: float = 0.05,
    jitter_range: int = 2,
    n_freq: int = 256,
    n_frames: int = 150,
    res: int = 1,
    noise_type: str = "white",
    jtc_noise=None,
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

    freqs = {t: [] for t in [1, 2]}
    freq_list_type1 = freq_list[1]
    for k in range(len(freq_list_type1)):
        f = freq_list_type1[k]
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
    an_base = np.tile(base_amps, (M, 1))
    phi = np.random.uniform(0, 2 * np.pi, size=(M, K))

    def build_signal(apply_intermittency: bool, apply_freq_shift: bool):
        an = an_base.copy()
        if apply_intermittency:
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
        S = np.zeros((M, T))
        label = np.zeros((M, n_freq))
        for m in range(M):
            for k in range(K):
                total_length = 0
                for freq_type in range(1, 6):
                    if k < total_length + len(freq_dict[freq_type]):
                        idx = k - total_length
                        f_total, label_total = freq_dict[freq_type][idx]
                        f = f_total[m]
                        if apply_freq_shift:
                            if random.random() < jitter_prob:
                                f += np.random.uniform(-jitter_range, jitter_range)
                        label_m = label_total[m]
                        break
                    total_length += len(freq_dict[freq_type])
                tempf = int(np.floor(label_m)) if np.floor(label_m) < n_freq else n_freq - 1
                label[m, tempf] = 1 if a[m, k] else 0
                S[m] += a[m, k] * np.cos(2 * np.pi * f * t / fs + phi[m, k])
        return S, label, a

    S_base, label_base, a_base = build_signal(False, False)
    S_aug, label_aug, a_aug = build_signal(intermittency, freq_shift)

    if noise_type != "white":
        S_base_flat = S_base.reshape(-1)
        S_aug_flat = S_aug.reshape(-1)
        Sxx_base = extract_spectrogram(S_base_flat, fs)[:n_frames, :n_freq]
        Sxx_aug = extract_spectrogram(S_aug_flat, fs)[:n_frames, :n_freq]
        Sxx_base, _, frame_start = add_noise_jtc(Sxx_base, snr, n_frames, jtc_noise, frame_start=None)
        Sxx_aug, _, _ = add_noise_jtc(Sxx_aug, snr, n_frames, jtc_noise, frame_start=frame_start)
    else:
        signal_power_base = np.mean(a_base**2 / 2)
        signal_power_aug = np.mean(a_aug**2 / 2)
        snr_linear = 10 ** (snr / 10)
        noise_var_base = signal_power_base / snr_linear
        noise_var_aug = signal_power_aug / snr_linear
        noise_base = np.random.normal(0, np.sqrt(noise_var_base), S_base.shape)
        noise_aug = np.random.normal(0, np.sqrt(noise_var_aug), S_aug.shape)
        Sxx_base = extract_spectrogram((S_base + noise_base).reshape(-1), fs)[:n_frames, :n_freq]
        Sxx_aug = extract_spectrogram((S_aug + noise_aug).reshape(-1), fs)[:n_frames, :n_freq]

    return Sxx_base, Sxx_aug, label_aug


def parse_args():
    parser = argparse.ArgumentParser(description="Generate simulated line spectrum data.")
    parser.add_argument("out_dir", type=str, help="Output directory for npy files.")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of samples to generate.")
    parser.add_argument("--snr", type=int, default=-10)
    parser.add_argument(
        "--mode",
        type=str,
        default="batch",
        choices=["batch", "snr_list"],
        help=(
            "Generation mode: batch uses --snr/--num-samples and saves plots only; "
            "snr_list uses --snr-list/--samples-per-snr and saves npy+plots."
        ),
    )
    parser.add_argument(
        "--snr-list",
        type=str,
        default=None,
        help="Comma-separated SNR list. When set, overrides --snr and uses --samples-per-snr.",
    )
    parser.add_argument(
        "--samples-per-snr",
        type=int,
        default=2000,
        help="Samples to generate for each SNR in --snr-list.",
    )
    parser.add_argument("--num-lines-type", type=str, default="L", choices=["S", "L"])
    parser.add_argument("--intermittency", action="store_true")
    parser.add_argument("--no-intermittency", dest="intermittency", action="store_false")
    parser.set_defaults(intermittency=True)
    parser.add_argument("--freq-shift", action="store_true")
    parser.add_argument("--no-freq-shift", dest="freq_shift", action="store_false")
    parser.set_defaults(freq_shift=True)
    parser.add_argument("--group", action="store_true")
    parser.add_argument("--no-group", dest="group", action="store_false")
    parser.set_defaults(group=True)
    parser.add_argument("--strong-weak", action="store_true")
    parser.add_argument("--no-strong-weak", dest="strong_weak", action="store_false")
    parser.set_defaults(strong_weak=False)
    parser.add_argument("--block-size", type=int, nargs=2, default=[6, 48])
    parser.add_argument("--intermittency-on-prob", type=float, default=0.8)
    parser.add_argument("--intermittency-on-variation", type=float, nargs=2, default=[0.7, 1.3])
    parser.add_argument("--intermittency-offscale", type=float, default=0.2)
    parser.add_argument("--jitter-prob", type=float, default=0.1)
    parser.add_argument("--jitter-range", type=int, default=2)
    parser.add_argument("--n-freq", type=int, default=256)
    parser.add_argument("--n-frames", type=int, default=256)
    parser.add_argument("--res", type=int, default=1)
    parser.add_argument("--noise-type", type=str, default="white")
    parser.add_argument("--jtc-noise", type=str, default=None, help="Path to npy noise file.")
    parser.add_argument("--flip", action="store_true", help="Apply time/frequency flip.")
    parser.add_argument("--flip-prob", type=float, default=0.5)
    parser.add_argument("--timemasking", action="store_true", help="Apply time masking.")
    parser.add_argument("--timemasking-length", type=int, default=20)
    parser.add_argument("--timemasking-value", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--gt-dir",
        type=str,
        default=None,
        help="Output directory for gt files (gt_*.txt, gt_val_*.txt). Defaults to out_dir if unset.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir) if args.gt_dir else out_dir
    gt_dir.mkdir(parents=True, exist_ok=True)

    jtc_noise = None
    if args.jtc_noise:
        jtc_noise = np.load(args.jtc_noise)

    snr_list = None
    if args.snr_list:
        snr_list = [int(x) for x in args.snr_list.split(",") if x.strip() != ""]
    if args.mode == "snr_list":
        if not snr_list:
            raise ValueError("mode=snr_list requires --snr-list to be provided.")
        total_samples = args.samples_per_snr * len(snr_list)
        snr_plan = []
        for snr in snr_list:
            snr_plan.extend([snr] * args.samples_per_snr)
    else:
        if snr_list:
            raise ValueError("mode=batch cannot be used with --snr-list; use --mode snr_list instead.")
        total_samples = args.num_samples
        snr_plan = [args.snr] * args.num_samples

    samples = []
    samples_by_snr = {}
    per_snr_split = max(1, args.samples_per_snr // 5) if args.mode == "snr_list" else max(1, args.num_samples // 5)
    for idx, snr in tqdm(enumerate(snr_plan), desc="Generating samples", total=total_samples):
        if args.seed is not None:
            sample_seed = args.seed + idx
            random.seed(sample_seed)
            np.random.seed(sample_seed)
            torch.manual_seed(sample_seed)
        if args.mode == "snr_list":
            idx_in_snr = idx % args.samples_per_snr
        else:
            idx_in_snr = idx

        if idx_in_snr < per_snr_split:
            spec_cfg = {
                "num_lines_type": 'S',
                "intermittency": args.intermittency,
                "freq_shift": args.freq_shift,
                "group": args.group,
                "strong_weak": args.strong_weak,
                "block_size": list(args.block_size),
                "intermittency_on_prob": args.intermittency_on_prob,
                "intermittency_on_variation": list(args.intermittency_on_variation),
                "intermittency_offscale": args.intermittency_offscale,
                "jitter_prob": args.jitter_prob,
                "jitter_range": args.jitter_range,
                "n_freq": args.n_freq,
                "n_frames": args.n_frames,
                "res": args.res,
                "noise_type": args.noise_type,
            }
        else:
            spec_cfg = {
                "num_lines_type": 'L',
                "intermittency": args.intermittency,
                "freq_shift": args.freq_shift,
                "group": args.group,
                "strong_weak": args.strong_weak,
                "block_size": list(args.block_size),
                "intermittency_on_prob": args.intermittency_on_prob,
                "intermittency_on_variation": list(args.intermittency_on_variation),
                "intermittency_offscale": args.intermittency_offscale,
                "jitter_prob": args.jitter_prob,
                "jitter_range": args.jitter_range,
                "n_freq": args.n_freq,
                "n_frames": args.n_frames,
                "res": args.res,
                "noise_type": args.noise_type,
            }

        noise_spec, spec, label = generate_spec(
            snr=snr,
            num_lines_type=spec_cfg["num_lines_type"],
            intermittency=spec_cfg["intermittency"],
            freq_shift=spec_cfg["freq_shift"],
            group=spec_cfg["group"],
            strong_weak=spec_cfg["strong_weak"],
            block_size=spec_cfg["block_size"],
            intermittency_on_prob=spec_cfg["intermittency_on_prob"],
            intermittency_on_variation=spec_cfg["intermittency_on_variation"],
            intermittency_offscale=spec_cfg["intermittency_offscale"],
            jitter_prob=spec_cfg["jitter_prob"],
            jitter_range=spec_cfg["jitter_range"],
            n_freq=spec_cfg["n_freq"],
            n_frames=spec_cfg["n_frames"],
            res=spec_cfg["res"],
            noise_type=spec_cfg["noise_type"],
            jtc_noise=jtc_noise,
        )
        spec_t = torch.from_numpy(spec.astype(np.float32))
        label_t = torch.from_numpy(label.astype(np.float32))
        if args.flip:
            flipper = SpectralFlipAugment("flip", flip_prob=args.flip_prob)
            spec_t, label_t = flipper.process(spec_t, label_t)
        if args.timemasking:
            masker = SpectralTimeMaskingAugment(
                "timemask",
                masking_length=args.timemasking_length,
                masking_value=args.timemasking_value,
            )
            spec_t = masker.process(spec_t)
        spec = spec_t.numpy()
        label = label_t.numpy()
        save_plots = True
        save_npy = args.mode == "snr_list"
        spec_path, label_path = save_triplet(noise_spec, spec, label, out_dir, idx, snr, save_plots, save_npy)
        if save_npy and spec_path is not None and label_path is not None:
            samples.append((spec_path, label_path))
            samples_by_snr.setdefault(snr, []).append((spec_path, label_path))

    if samples and args.mode == "snr_list":
        rng = random.Random(args.seed)
        for snr, items in samples_by_snr.items():
            rng.shuffle(items)
            split_idx = int(len(items) * 0.9)
            train_samples = items[:split_idx]
            val_samples = items[split_idx:]

            train_gt = gt_dir / f"gt_{snr}.txt"
            val_gt = gt_dir / f"gt_val_{snr}.txt"
            with open(train_gt, "w") as f_train:
                for spec_path, label_path in train_samples:
                    f_train.write(f"{spec_path.resolve()} {label_path.resolve()}\n")
            with open(val_gt, "w") as f_val:
                for spec_path, label_path in val_samples:
                    f_val.write(f"{spec_path.resolve()} {label_path.resolve()}\n")

    print(f"Saved {len(samples)} samples to {out_dir}")


def save_triplet(
    noise_spec: np.ndarray,
    spec: np.ndarray,
    label: np.ndarray,
    out_dir: Path,
    idx: int,
    snr: int,
    save_plots: bool,
    save_npy: bool,
) -> Tuple[Optional[Path], Optional[Path]]:
    spec_path = None
    label_path = None
    if save_npy:
        spec_path = out_dir / f"spec_snr{snr}_{idx}.npy"
        label_path = out_dir / f"label_snr{snr}_{idx}.npy"
        np.save(spec_path, spec)
        np.save(label_path, label)

    if not save_plots:
        return spec_path, label_path

    plt.figure(figsize=(6, 4), dpi=120)
    plt.imshow(noise_spec, cmap="winter", aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("noise_spec")
    plt.tight_layout()
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Time (s)')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_dir / f"noise_snr{snr}_{idx}.png", bbox_inches="tight")

    plt.close()
    plt.figure(figsize=(6, 4), dpi=120)
    plt.imshow(np.log10(noise_spec + 1e-9), cmap="viridis", aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("noise_spec_log")
    plt.tight_layout()
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Time (s)')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_dir / f"noise_snr{snr}_{idx}_log.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4), dpi=120)
    plt.imshow(spec, cmap="winter", aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("spec")
    plt.tight_layout()
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Time (s)')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_dir / f"spec_snr{snr}_{idx}.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4), dpi=120)
    plt.imshow(np.log10(spec + 1e-9), cmap="viridis", aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("spec_log")
    plt.tight_layout()
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Time (s)')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_dir / f"spec_snr{snr}_{idx}_log.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4), dpi=120)
    plt.imshow(label, cmap="binary", aspect="auto", origin="lower")
    plt.colorbar()
    plt.title("label")
    plt.tight_layout()
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Time (s)')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_dir / f"label_snr{snr}_{idx}.png", bbox_inches="tight")
    plt.close()
    return spec_path, label_path


if __name__ == "__main__":
    main()
