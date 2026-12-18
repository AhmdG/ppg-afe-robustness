"""Chebyshev-II bandpass — the exact filter the frozen models were trained on."""
from __future__ import annotations
import numpy as np
from scipy.signal import cheby2, sosfiltfilt


def make_bandpass_sos(fs: float = 125.0, order: int = 4, rs: float = 20.0,
                      band_hz=(0.5, 8.0)) -> np.ndarray:
    """cheby2(N=4, rs=20 dB, Wn=[0.5, 8] Hz, btype='bandpass', sos). Defaults = frozen contract."""
    return cheby2(order, rs, list(band_hz), btype="bandpass", fs=fs, output="sos")


def apply_with_context(sos: np.ndarray, context: np.ndarray, sl: slice) -> np.ndarray:
    """Filter the whole context once, then slice out the target window.

    `context` MUST be a continuous concatenation of adjacent segments
    (produced by add_context). Filter state is never reset inside the context.
    """
    filtered = sosfiltfilt(sos, np.asarray(context, dtype=np.float64))
    return filtered[sl]