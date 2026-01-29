"""
Full simulator (time-domain -> unified STFT) to generate 256x256 spectrograms (Δf=1Hz)
and a "blob with hidden lines": within a 10-20 Hz band there are K (>=2) lines that
appear/disappear (piecewise amplitude + gaps) and are slightly frequency-jittered (FM random walk),
plus a narrowband noise pedestal to make the region look like a strong irregular energy cluster.

- Spectrogram size: 256 (freq bins) x 256 (time frames)
- Frequency resolution: 1 Hz (fs=256, nfft=256)
- Uses the SAME STFT for all samples.

Outputs:
  spec: (256,256) normalized log magnitude [0,1]
  meta: dictionary describing inserted components (especially blob band and true line freqs)

Dependencies:
  numpy, scipy
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
from scipy.signal import stft, butter, filtfilt


# =========================
# Config
# =========================

@dataclass
class STFTConfig:
    fs: int = 256
    nfft: int = 256
    nperseg: int = 256
    noverlap: int = 128
    window: str = "hann"

    @property
    def hop(self) -> int:
        return self.nperseg - self.noverlap

    @property
    def frames(self) -> int:
        return 256

    @property
    def signal_len(self) -> int:
        # T = 1 + (N - nperseg)/hop  =>  N = nperseg + hop*(T-1)
        return self.nperseg + self.hop * (self.frames - 1)


# =========================
# Utility: envelopes / masks
# =========================

def piecewise_gain(n: int, fs: int,
                   seg_len_range: Tuple[float, float] = (0.15, 0.8),
                   gain_range: Tuple[float, float] = (0.2, 1.2),
                   rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Piecewise-constant amplitude envelope."""
    rng = np.random.default_rng() if rng is None else rng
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
                     num_gaps_range: Tuple[int, int] = (1, 4),
                     gap_dur_range: Tuple[float, float] = (0.05, 0.25),
                     rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Binary mask with random silent gaps (0/1)."""
    rng = np.random.default_rng() if rng is None else rng
    m = np.ones(n, dtype=np.float32)
    num_gaps = rng.integers(num_gaps_range[0], num_gaps_range[1] + 1)
    for _ in range(num_gaps):
        gap_len = int(rng.uniform(*gap_dur_range) * fs)
        if gap_len <= 0 or gap_len >= n:
            continue
        start = rng.integers(0, n - gap_len)
        m[start:start + gap_len] = 0.0
    return m


def smooth_fade(n: int, fs: int,
                fade_in_s: float = 0.05,
                fade_out_s: float = 0.05) -> np.ndarray:
    """Optional smooth fade-in/out envelope to avoid hard edges."""
    env = np.ones(n, dtype=np.float32)
    fi = int(fade_in_s * fs)
    fo = int(fade_out_s * fs)
    if fi > 1:
        env[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    if fo > 1:
        env[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    return env


# =========================
# Filters
# =========================

def bandpass_filter(x: np.ndarray, fs: int, f1: float, f2: float, order: int = 4) -> np.ndarray:
    """Butter bandpass + filtfilt (zero-phase)."""
    nyq = 0.5 * fs
    f1c = max(f1 / nyq, 1e-6)
    f2c = min(f2 / nyq, 0.999999)
    b, a = butter(order, [f1c, f2c], btype="bandpass")
    return filtfilt(b, a, x).astype(np.float32)


# =========================
# Tone / chirp primitives
# =========================

def synth_tone(n: int, fs: int, f0: float, amp_env: np.ndarray,
               phase0: Optional[float] = None) -> np.ndarray:
    """Plain sinusoidal tone with amplitude envelope."""
    if phase0 is None:
        phase0 = np.random.rand() * 2 * np.pi
    t = np.arange(n, dtype=np.float32) / fs
    return (np.cos(2 * np.pi * f0 * t + phase0).astype(np.float32) * amp_env.astype(np.float32))


def synth_linear_chirp(n: int, fs: int, f_start: float, f_end: float,
                       amp_env: np.ndarray, phase0: Optional[float] = None) -> np.ndarray:
    """Linear chirp by integrating instantaneous frequency."""
    if phase0 is None:
        phase0 = np.random.rand() * 2 * np.pi
    t = np.arange(n, dtype=np.float32) / fs
    T = (n - 1) / fs
    k = (f_end - f_start) / max(T, 1e-6)
    phi = 2 * np.pi * (f_start * t + 0.5 * k * t * t) + phase0
    return (np.cos(phi).astype(np.float32) * amp_env.astype(np.float32))


# =========================
# FM random walk helper
# =========================

def fm_random_walk_freq(dur_n: int, fs: int, f0: float,
                        f_low: float, f_high: float,
                        update_ms: int, step_std_hz: float,
                        rng: np.random.Generator) -> np.ndarray:
    """
    Generate a piecewise-constant frequency sequence f[n] (random walk),
    updated every update_step samples, clamped with reflection to [f_low, f_high].
    """
    update_step = max(int(fs * update_ms / 1000.0), 1)
    num_updates = int(np.ceil(dur_n / update_step))
    f = np.zeros(dur_n, dtype=np.float32)
    f_cur = float(np.clip(f0, f_low, f_high))
    idx = 0
    for _ in range(num_updates):
        f_cur += rng.normal(0.0, step_std_hz)
        # reflect boundaries
        if f_cur < f_low:
            f_cur = f_low + (f_low - f_cur)
        if f_cur > f_high:
            f_cur = f_high - (f_cur - f_high)

        f[idx:idx + update_step] = f_cur
        idx += update_step
        if idx >= dur_n:
            break
    return f[:dur_n]


def synth_fm_tone(dur_n: int, fs: int, f_seq: np.ndarray,
                  amp_env: np.ndarray,
                  phase_noise_std: float,
                  rng: np.random.Generator) -> np.ndarray:
    """
    FM tone given per-sample frequency f_seq, with optional small phase noise.
    phase_noise_std is per-sample additive noise to phase increment.
    """
    phi = np.zeros(dur_n, dtype=np.float32)
    phi0 = rng.uniform(0, 2 * np.pi)

    if phase_noise_std > 0:
        pn = rng.normal(0.0, phase_noise_std, size=dur_n).astype(np.float32)
    else:
        pn = None

    for i in range(1, dur_n):
        inc = 2 * np.pi * f_seq[i] / fs
        if pn is not None:
            inc += pn[i]
        phi[i] = phi[i - 1] + inc

    tone = np.cos(phi + phi0).astype(np.float32)
    return tone * amp_env.astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float32) ** 2) + 1e-8))


def snr_db_to_power_ratio(snr_db: float) -> float:
    return 10 ** (snr_db / 10.0)


# =========================
# Blob-with-hidden-lines (your requested style)
# =========================

def add_blob_with_hidden_lines(
    x: np.ndarray, cfg: STFTConfig,
    f_center: float,
    bandwidth_hz: float,
    K_lines: int,
    duration_s: Tuple[float, float],
    # pedestal (narrowband noise) strength relative to local background
    blob_noise_snr_db: Tuple[float, float] = (8.0, 16.0),
    # each hidden line RMS relative to blob pedestal RMS (negative means weaker)
    line_db_relative_to_blob: Tuple[float, float] = (-16.0, -6.0),
    # hidden-line "flicker" controls
    use_piecewise_amp: bool = True,
    use_gaps: bool = True,
    amp_seg_len_range: Tuple[float, float] = (0.12, 0.7),
    amp_gain_range: Tuple[float, float] = (0.05, 1.2),
    gaps_num_range: Tuple[int, int] = (1, 4),
    gaps_dur_range: Tuple[float, float] = (0.05, 0.25),
    # slight frequency jitter (keep it small so it still looks like lines, not a whole band)
    fm_update_ms: Tuple[int, int] = (5, 15),
    fm_step_std_hz: Tuple[float, float] = (0.05, 0.35),
    phase_noise_std: Tuple[float, float] = (0.0, 0.002),
    # keep lines separated
    min_sep_hz: float = 2.0,
    # make blob irregular
    base_env_seg_len_range: Tuple[float, float] = (0.2, 1.0),
    base_env_gain_range: Tuple[float, float] = (0.6, 1.4),
    base_gaps_num_range: Tuple[int, int] = (0, 2),
    base_gaps_dur_range: Tuple[float, float] = (0.05, 0.15),
    seed: Optional[int] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Insert a blob segment into time-domain signal x.
    Returns (x, meta_blob).
    """
    rng = np.random.default_rng(seed)
    fs = cfg.fs
    n = len(x)

    # duration and location
    dur = 256
    dur_n = int(np.clip(dur * fs, 1, n))
    start = int(rng.integers(0, n - dur_n + 1))
    end = start + dur_n

    # band
    B = float(bandwidth_hz)
    f1 = float(np.clip(f_center - B / 2, 1.0, fs / 2 - 2.0))
    f2 = float(np.clip(f_center + B / 2, f1 + 1.0, fs / 2 - 1.0))

    # (A) pedestal: narrowband noise lifted above local background
    local_bg = x[start:end].astype(np.float32)
    bg_rms = rms(local_bg)
    snr_db = float(rng.uniform(blob_noise_snr_db[0], blob_noise_snr_db[1]))
    target_blob_power = (bg_rms ** 2) * snr_db_to_power_ratio(snr_db)
    target_blob_rms = float(np.sqrt(target_blob_power))

    w = rng.standard_normal(dur_n).astype(np.float32)
    w_bp = bandpass_filter(w, fs, f1, f2, order=4)
    w_bp = w_bp * (target_blob_rms / (rms(w_bp) + 1e-8))

    base_env = piecewise_gain(dur_n, fs,
                              seg_len_range=base_env_seg_len_range,
                              gain_range=base_env_gain_range, rng=rng)
    base_env *= random_gaps_mask(dur_n, fs,
                                 num_gaps_range=base_gaps_num_range,
                                 gap_dur_range=base_gaps_dur_range, rng=rng)
    base_env *= smooth_fade(dur_n, fs, 0.03, 0.03)
    pedestal = w_bp * base_env

    # (B) choose K hidden-line center freqs in the band
    K_lines = int(max(2, K_lines))
    lines_freqs: List[float] = []
    tries = 0
    while len(lines_freqs) < K_lines and tries < 400:
        f_try = float(rng.uniform(f1 + 0.8, f2 - 0.8))
        if all(abs(f_try - ff) >= min_sep_hz for ff in lines_freqs):
            lines_freqs.append(f_try)
        tries += 1
    if len(lines_freqs) < K_lines:
        lines_freqs = list(np.linspace(f1 + 1.0, f2 - 1.0, K_lines).astype(float))

    # (C) synth K hidden lines
    lines_sig = np.zeros(dur_n, dtype=np.float32)
    for fk in lines_freqs:
        # amplitude env
        env = np.ones(dur_n, dtype=np.float32)

        if use_piecewise_amp:
            env *= piecewise_gain(dur_n, fs,
                                  seg_len_range=amp_seg_len_range,
                                  gain_range=amp_gain_range, rng=rng)
        if use_gaps:
            env *= random_gaps_mask(dur_n, fs,
                                    num_gaps_range=gaps_num_range,
                                    gap_dur_range=gaps_dur_range, rng=rng)

        env *= smooth_fade(dur_n, fs, 0.02, 0.02)

        # slight FM jitter
        upd = int(rng.integers(fm_update_ms[0], fm_update_ms[1] + 1))
        step_std = float(rng.uniform(fm_step_std_hz[0], fm_step_std_hz[1]))
        f_seq = fm_random_walk_freq(dur_n, fs, fk, f1, f2, upd, step_std, rng)

        # slight phase noise (coherence break)
        pn_std = float(rng.uniform(phase_noise_std[0], phase_noise_std[1]))

        tone = synth_fm_tone(dur_n, fs, f_seq, env, pn_std, rng)

        # set line RMS relative to blob pedestal RMS
        rel_db = float(rng.uniform(line_db_relative_to_blob[0], line_db_relative_to_blob[1]))
        target_line_power = (target_blob_rms ** 2) * snr_db_to_power_ratio(rel_db)
        target_line_rms = float(np.sqrt(target_line_power))
        tone = tone * (target_line_rms / (rms(tone) + 1e-8))

        lines_sig += tone.astype(np.float32)

    # combine blob
    blob = pedestal + lines_sig
    x[start:end] += blob.astype(np.float32)

    meta = {
        "start": start, "end": end,
        "f_band": (f1, f2),
        "f_center": float(f_center),
        "bandwidth_hz": float(bandwidth_hz),
        "K_lines": int(K_lines),
        "line_freqs": [float(v) for v in lines_freqs],
        "blob_noise_snr_db": snr_db
    }
    return x, meta


# =========================
# STFT -> 256x256 spectrogram
# =========================

def stft_to_256x256(x: np.ndarray, cfg: STFTConfig,
                    log_compress: bool = True,
                    normalize_01: bool = True) -> np.ndarray:
    """
    Compute STFT with return_onesided=False so frequency axis is 256 bins.
    Returns log-magnitude spectrogram normalized to [0,1] with shape (256,256).
    """
    f, t, Z = stft(
        x, fs=cfg.fs, window=cfg.window,
        nperseg=cfg.nperseg, noverlap=cfg.noverlap, nfft=cfg.nfft,
        return_onesided=False, padded=False, boundary=None
    )
    mag = np.abs(Z).astype(np.float32)  # (256, T)

    spec = np.log1p(mag) if log_compress else mag

    # ensure 256x256
    F, T = spec.shape
    if F != 256:
        spec = spec[:256, :] if F > 256 else np.pad(spec, ((0, 256 - F), (0, 0)))
    if T != 256:
        spec = spec[:, :256] if T > 256 else np.pad(spec, ((0, 0), (0, 256 - T)))

    if normalize_01:
        mn = float(spec.min())
        mx = float(spec.max())
        spec = (spec - mn) / (mx - mn + 1e-8)

    return spec.astype(np.float32)


# =========================
# Full sample generator (background + tones + chirps + blob)
# =========================

def generate_one_sample(
    cfg: STFTConfig,
    seed: int,
    # background
    background_noise_std: Tuple[float, float] = (0.01, 0.03),
    # normal lines
    num_tones: Tuple[int, int] = (2, 4),
    tone_amp_range: Tuple[float, float] = (0.03, 0.20),
    tone_use_gaps_prob: float = 0.4,
    # chirps
    num_chirps: Tuple[int, int] = (2, 4),
    chirp_amp_range: Tuple[float, float] = (0.02, 0.12),
    chirp_span_hz: Tuple[int, int] = (5, 35),
    # blob-with-hidden-lines
    add_blob_prob: float = 1,
    blob_bandwidth_range: Tuple[int, int] = (10, 20),
    blob_K_lines_choices: Tuple[int, ...] = (2, 3, 4),
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Returns:
      x: time-domain signal
      spec: (256,256) spectrogram
      meta: dict with details (incl. blob if inserted)
    """
    rng = np.random.default_rng(seed)
    fs = cfg.fs
    N = cfg.signal_len
    x = np.zeros(N, dtype=np.float32)

    # background noise
    bg_std = float(rng.uniform(background_noise_std[0], background_noise_std[1]))
    x += (bg_std * rng.standard_normal(N)).astype(np.float32)

    meta: Dict = {"seed": int(seed)}

    # --- add normal tones ---
    n_tones = int(rng.integers(num_tones[0], num_tones[1] + 1))
    tone_list = []
    for _ in range(n_tones):
        # avoid DC and Nyquist
        f0 = int(rng.integers(5, fs // 2 - 5))
        amp = float(rng.uniform(tone_amp_range[0], tone_amp_range[1]))

        env = piecewise_gain(N, fs, seg_len_range=(0.2, 1.2), gain_range=(0.2, 1.2), rng=rng)
        if rng.random() < tone_use_gaps_prob:
            env *= random_gaps_mask(N, fs, num_gaps_range=(1, 3), gap_dur_range=(0.05, 0.2), rng=rng)
        env *= smooth_fade(N, fs, 0.02, 0.02)

        sig = synth_tone(N, fs, f0, env, phase0=rng.uniform(0, 2 * np.pi))
        # set RMS roughly by scaling env amplitude
        sig = sig * amp
        x += sig.astype(np.float32)
        tone_list.append({"f0": f0, "amp": amp})

    meta["tones"] = tone_list

    # --- add chirps ---
    n_chirps = int(rng.integers(num_chirps[0], num_chirps[1] + 1))
    chirp_list = []
    for _ in range(n_chirps):
        f_start = int(rng.integers(5, fs // 2 - 25))
        span = int(rng.integers(chirp_span_hz[0], chirp_span_hz[1] + 1))
        f_end = int(np.clip(f_start + span, 5, fs // 2 - 5))
        amp = float(rng.uniform(chirp_amp_range[0], chirp_amp_range[1]))

        env = piecewise_gain(N, fs, seg_len_range=(0.2, 1.0), gain_range=(0.3, 1.2), rng=rng)
        env *= smooth_fade(N, fs, 0.02, 0.02)

        sig = synth_linear_chirp(N, fs, f_start, f_end, env, phase0=rng.uniform(0, 2 * np.pi))
        sig = sig * amp
        x += sig.astype(np.float32)
        chirp_list.append({"f_start": f_start, "f_end": f_end, "amp": amp})

    meta["chirps"] = chirp_list

    # --- add blob-with-hidden-lines ---
    meta_blob = None
    if rng.random() < add_blob_prob:
        f_center = float(rng.integers(10, fs // 2 - 10))
        B = float(rng.integers(blob_bandwidth_range[0], blob_bandwidth_range[1] + 1))
        K = int(rng.choice(blob_K_lines_choices))

        x, meta_blob = add_blob_with_hidden_lines(
            x, cfg,
            f_center=f_center,
            bandwidth_hz=B,
            K_lines=K,
            duration_s=(0.6, 2.5),
            blob_noise_snr_db=(8.0, 16.0),
            line_db_relative_to_blob=(-16.0, -6.0),
            use_piecewise_amp=True,
            use_gaps=True,
            fm_update_ms=(5, 15),
            fm_step_std_hz=(0.05, 0.35),
            phase_noise_std=(0.0, 0.002),
            seed=int(rng.integers(1, 1_000_000_000))
        )
        meta["blob"] = meta_blob
    else:
        meta["blob"] = None

    # --- STFT -> 256x256 ---
    spec = stft_to_256x256(x, cfg, log_compress=True, normalize_01=True)
    return x, spec, meta


# =========================
# Batch generator (optional)
# =========================

def generate_dataset(
    n_samples: int,
    seed: int = 0,
    cfg: Optional[STFTConfig] = None
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Generate a dataset of spectrograms (n_samples, 256, 256) and metadata list.
    """
    cfg = STFTConfig() if cfg is None else cfg
    specs = np.zeros((n_samples, 256, 256), dtype=np.float32)
    metas: List[Dict] = []
    base_rng = np.random.default_rng(seed)
    for i in range(n_samples):
        s = int(base_rng.integers(0, 2**31 - 1))
        _, spec, meta = generate_one_sample(cfg, seed=s)
        specs[i] = spec
        metas.append(meta)
    return specs, metas


# =========================
# Demo (no plotting to keep it minimal)
# =========================
import matplotlib.pyplot as plt

if __name__ == "__main__":
    cfg = STFTConfig()
    x, spec, meta = generate_one_sample(cfg, seed=42)

    print("spec shape:", spec.shape)          # (256, 256)
    plt.figure(figsize=(6, 6))
    plt.imshow(spec.T, origin="lower", aspect="auto", cmap="viridis")
    plt.colorbar(label="log1p magnitude (norm)")
    plt.title("Simulated Spectrogram")
    plt.xlabel("Time Frame")
    plt.ylabel("Frequency Bin")
    plt.tight_layout()
    plt.savefig('./temp.png')


