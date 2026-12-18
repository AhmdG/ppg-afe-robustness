"""Uniform N-bit mid-tread quantizer with a FIXED range (spec §4.5).

Range convention (v_offset is the mid-scale value, V_FS the full span):
    codes k in [-2^(N-1), 2^(N-1) - 1],  step = V_FS / 2^N
    levels  = v_offset + k * step        -> exactly 2^N distinct levels
    min     = v_offset - V_FS/2
    max     = v_offset + V_FS/2 - step

V_FS / v_offset are chosen ONCE from a clean characterization set and frozen;
they are never rescaled per evaluation window.

NOTE (raw PulseDB PPG has a large positive DC, e.g. ~20..67 a.u.):
a range centred on 0 wastes most of the codes. Use ``choose_range`` (offset
aware) unless the signal has been AC-coupled upstream.
"""
from __future__ import annotations
import numpy as np


def choose_range(clean_windows, utilization: float, headroom: float = 1.0
                 ) -> tuple[float, float]:
    """(v_fs, v_offset) so that the clean peak-to-peak span occupies
    ``utilization`` of V_FS, widened by ``headroom``; centred on the clean
    mid-range. utilization=1, headroom=1 -> clean extrema land exactly on the
    range edges."""
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    if headroom < 1.0:
        raise ValueError("headroom must be >= 1")
    lo = min(float(np.min(w)) for w in clean_windows)
    hi = max(float(np.max(w)) for w in clean_windows)
    if not hi > lo:
        raise ValueError("clean windows have zero span")
    return (hi - lo) * headroom / utilization, 0.5 * (hi + lo)


def choose_v_fs(clean_windows, utilization: float, headroom: float = 1.0) -> float:
    """Zero-centred variant (AC-coupled signal): V_FS = 2*peak*headroom/utilization,
    i.e. utilization = peak / (V_FS/2). Call ONCE on clean characterization data."""
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    if headroom < 1.0:
        raise ValueError("headroom must be >= 1")
    peak = max(float(np.max(np.abs(w))) for w in clean_windows)
    return 2.0 * peak * headroom / utilization


def quantize(x: np.ndarray, n_bits: int, v_fs: float, v_offset: float = 0.0) -> np.ndarray:
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    if not v_fs > 0:
        raise ValueError("v_fs must be > 0")
    x = np.asarray(x, dtype=np.float64)
    step = v_fs / (2 ** n_bits)
    k = np.round((x - v_offset) / step)
    k = np.clip(k, -(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1)
    return v_offset + k * step
