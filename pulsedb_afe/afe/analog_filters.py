"""Causal Butterworth analog front-end models (spec §4.1).

Applied to the WHOLE context with sosfilt (state carried across adjacent
windows, steady-state initialised), then sliced by the caller.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


def _check(fc_hz: float, fs: float, order: int):
    if order < 1:
        raise ValueError("order must be >= 1")
    if not (0 < fc_hz < fs / 2):
        raise ValueError(f"fc_hz must be in (0, {fs / 2})")


def make_analog_lowpass(fc_hz: float, fs: float, order: int = 2) -> np.ndarray:
    _check(fc_hz, fs, order)
    return butter(N=order, Wn=fc_hz, btype="low", fs=fs, output="sos")


def make_analog_highpass(fc_hz: float, fs: float, order: int = 2) -> np.ndarray:
    _check(fc_hz, fs, order)
    return butter(N=order, Wn=fc_hz, btype="high", fs=fs, output="sos")


def apply_causal(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Causal filter, state initialised to the steady state of x[0]. One call per context."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    y, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])
    return y
