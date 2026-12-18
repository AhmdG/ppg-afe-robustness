"""Anti-alias -> sample at fs_target -> reconstruct to fs_nominal (spec §4.4).

Length is preserved (the frozen model needs 1250 samples).

Stages
  1. Causal Butterworth anti-alias, order 4, fc = 0.45 * fs_target, steady-state
     initialised (no start-up transient on DC-offset signals).
     NB: a 4th-order Butterworth only gives ~ -5 .. -6 dB at fs_target/2, so
     some aliasing of content between fs_target/2 and the nominal Nyquist
     remains by design; this is a model of a modest real front-end, not an
     ideal brick-wall.
  2. Sampling at EXACT instants t_k = k / fs_target (cubic-spline read-out of the
     125 Hz grid; exact grid points when 125/fs_target is an integer).
  3. Reconstruction with ``resample_poly`` (its own linear-phase FIR acts as
     the reconstruction / anti-imaging filter; the AA filter is NOT applied twice).
"""
from __future__ import annotations
from fractions import Fraction
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfilt, sosfilt_zi, resample_poly


def anti_alias_sos(fs_target: float, fs_nominal: float = 125.0, order: int = 4) -> np.ndarray:
    return butter(N=order, Wn=0.45 * fs_target, btype="low", fs=fs_nominal, output="sos")


def simulate_sampling(context: np.ndarray, fs_target: float | None,
                      fs_nominal: float = 125.0, aa_order: int = 4) -> np.ndarray:
    x = np.asarray(context, dtype=np.float64)
    if fs_target is None or fs_target == fs_nominal:
        return x.copy()
    if not fs_target > 0:
        raise ValueError("fs_target must be > 0")
    if fs_target > fs_nominal:
        raise ValueError(f"fs_target={fs_target} > fs_nominal={fs_nominal}: "
                         "up-sampling beyond the recorded rate is not supported")
    if x.size < 8:
        return x.copy()

    sos = anti_alias_sos(fs_target, fs_nominal, aa_order)
    y, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])

    step = fs_nominal / fs_target                      # input samples per ADC sample
    pos = np.arange(0.0, len(y) - 1 + 1e-9, step)      # exact sampling instants
    grid = np.arange(len(y))
    if abs(step - round(step)) < 1e-12:
        dec = y[np.round(pos).astype(int)]
    else:
        dec = CubicSpline(grid, y)(pos)

    ratio = Fraction(fs_nominal / fs_target).limit_denominator(1000)
    recon = resample_poly(dec, up=ratio.numerator, down=ratio.denominator, padtype="line")  # 'line': no zero-pad edge transient on DC-offset signals

    n = len(x)
    if len(recon) >= n:
        return recon[:n]
    return np.pad(recon, (0, n - len(recon)), mode="edge")
