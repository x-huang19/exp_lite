"""Native 256-by-256 input grid for tonal-attribution experiments."""
import numpy as np

from src.data.preprocess.spec_augment import extract_spectrogram


SAMPLE_RATE_HZ = 2000
WINDOW_S = 1
HOP_S = 1
BIN_HZ = 1
TIME_FRAMES = 256
FREQUENCY_BINS = 256
TILE_ORIGINS_HZ = (30, 244)
OVERLAP_OWNERSHIP_HZ = 265


def check_tile(magnitude, centers_s, origin_hz):
    """Reject a changed grid; never resize or normalize the input."""
    if (magnitude.shape != (TIME_FRAMES, FREQUENCY_BINS) or magnitude.dtype != np.float32
            or not np.isfinite(magnitude).all() or magnitude.min() < 0):
        raise ValueError("expected finite, nonnegative float32 magnitude [256 time, 256 frequency]")
    if (centers_s.shape != (TIME_FRAMES,) or not np.isfinite(centers_s).all()
            or not np.allclose(np.diff(centers_s), HOP_S, rtol=0, atol=1e-12)):
        raise ValueError("expected 256 frame centers spaced by one second")
    if origin_hz != int(origin_hz) or origin_hz < 0 or origin_hz+FREQUENCY_BINS-1 > SAMPLE_RATE_HZ//2:
        raise ValueError("expected an integer-Hz tile inside the native DFT")


def fixed_tiles(wave, start_sample):
    """Cut one physical clip and select the two fixed bands without resampling."""
    stop = start_sample + TIME_FRAMES*SAMPLE_RATE_HZ
    if start_sample < 0 or stop > len(wave):
        raise ValueError("fixed-grid windows require 256 complete seconds")
    centers = (start_sample+(np.arange(TIME_FRAMES)+.5)*SAMPLE_RATE_HZ)/SAMPLE_RATE_HZ
    full = extract_spectrogram(np.asarray(wave[start_sample:stop], dtype=np.float32), SAMPLE_RATE_HZ,
                               WINDOW_S*1000, HOP_S*1000, TILE_ORIGINS_HZ[-1]+FREQUENCY_BINS)
    for origin in TILE_ORIGINS_HZ:
        tile = full[:, origin:origin+FREQUENCY_BINS].copy()
        check_tile(tile, centers, origin)
        frequency = origin + np.arange(FREQUENCY_BINS)
        own = frequency < OVERLAP_OWNERSHIP_HZ if origin == TILE_ORIGINS_HZ[0] else frequency >= OVERLAP_OWNERSHIP_HZ
        yield origin, tile, centers, own
