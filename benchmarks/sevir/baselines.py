"""Training-free SEVIR forecasters used to validate the eval harness."""

from __future__ import annotations

import numpy as np

from benchmarks.sevir.dataset import OUTPUT_FRAMES


def persistence(x: np.ndarray) -> np.ndarray:
    """Repeat the last input frame for all 12 output steps."""
    return np.repeat(x[-1:], OUTPUT_FRAMES, axis=0)


def zeros(x: np.ndarray) -> np.ndarray:
    """Predict no precipitation everywhere (sanity floor)."""
    return np.zeros((OUTPUT_FRAMES, *x.shape[1:]), dtype=x.dtype)
