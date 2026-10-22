"""Callable adapter for the repository's existing HMM line-spectrum baseline."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np


def baseline_mask(spectrum_tf: np.ndarray, hmm_root: Optional[str] = None) -> np.ndarray:
    """Return the existing HMM detector's binary mask for a [T,F] v4 sample.

    The current HMM extractor accepts exactly a 256x256 frequency-by-time
    image. Its native thresholds and tuned config are retained; the output is
    binary, so callers can score it at any frozen probability threshold above
    zero. No training or new path-scoring model is introduced here.
    """
    image = np.asarray(spectrum_tf)
    if image.ndim != 2 or image.shape != (256, 256):
        raise ValueError(f"expected v4 [T,F] shape (256,256), got {image.shape}")
    if not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError("spectrum must contain finite nonnegative magnitudes")

    root = Path(hmm_root or os.environ.get("HMM_LINE_SPEC_ROOT", "/workplace/hmm_line_spec"))
    if not root.is_dir():
        raise FileNotFoundError(f"existing HMM source tree not found: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    extractor = importlib.import_module("hmm_line_extractor")
    cfg = extractor.make_line_spectrum_tuned_config(image_shape=(256, 256))
    # The existing implementation consumes frequency x time and renders the
    # same orientation; convert back to the shared evaluation [T,F] contract.
    result = extractor.detect_lines_hmm(image.T.astype(np.float64, copy=False), cfg)
    return np.asarray(result.mask, dtype=np.float32).T
