"""Additive white Gaussian noise (spec §4.3).

SNR is defined against an AC-RMS reference that is computed ONCE per
subject / recording interval (never per evaluation window). The resulting
sigma is then frozen and passed in via ``AFEConfig.noise_sigma``.

Reproducibility / independence rules enforced here:
  * every segment must get its own independent noise stream -> use
    ``segment_rng(realization, *segment_key)``;
  * the noise that lands on the centre window must not depend on how many
    context segments happen to surround it -> ``add_white_gaussian_ctx``
    draws the centre first.
"""
from __future__ import annotations
import numpy as np


def window_ac_rms(window: np.ndarray) -> float:
    w = np.asarray(window, dtype=np.float64).ravel()
    if w.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((w - w.mean()) ** 2)))


def reference_ac_rms(windows, sos: np.ndarray | None = None) -> float:
    """Aggregate AC RMS over clean windows of one recording interval.

    sos=None  -> broadband AC RMS of the raw window (includes baseline drift).
    sos given -> AC RMS after that filter (e.g. the 0.5-8 Hz pulsatile band
                 from ``make_bandpass_sos``), which is the more meaningful
                 reference when raw windows carry large baseline wander.
    """
    from scipy.signal import sosfiltfilt
    vals = []
    for w in windows:
        w = np.asarray(w, dtype=np.float64)
        if sos is not None:
            w = sosfiltfilt(sos, w)
        vals.append(window_ac_rms(w))
    return float(np.sqrt(np.mean(np.square(vals)))) if vals else 0.0


def set_sigma_from_snr(ac_rms_ref: float, snr_db: float) -> float:
    if not ac_rms_ref > 0:
        raise ValueError("ac_rms_ref must be > 0")
    return float(ac_rms_ref / (10.0 ** (snr_db / 20.0)))


def inband_snr_gain_db(fs: float = 125.0, band_hz: tuple[float, float] = (0.5, 8.0)) -> float:
    """How much better the SNR *seen by the model* is than SNR_added.

    White noise spreads over 0..fs/2; the digital band-pass keeps only
    (f_hi - f_lo)/(fs/2) of it. For 125 Hz and 0.5-8 Hz this is ~ +9.3 dB.
    Report it next to SNR_added when interpreting noise sweeps.
    """
    frac = (band_hz[1] - band_hz[0]) / (fs / 2.0)
    return float(-10.0 * np.log10(frac))


def segment_rng(realization: int, *segment_key: int) -> np.random.Generator:
    """Independent, reproducible stream per (realization, subject, segment...)."""
    ss = np.random.SeedSequence([int(realization), *[int(k) for k in segment_key]])
    return np.random.default_rng(ss)


def add_white_gaussian(x: np.ndarray, sigma: float,
                       rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    return x + rng.normal(0.0, sigma, size=x.shape)


def add_white_gaussian_ctx(context: np.ndarray, sl: slice, sigma: float,
                           rng: np.random.Generator) -> np.ndarray:
    """Noise for a whole context; the centre slice is drawn FIRST so its noise
    is identical regardless of how many neighbour segments the context has."""
    x = np.asarray(context, dtype=np.float64)
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    noise = np.empty_like(x)
    n_c = sl.stop - sl.start
    noise[sl] = rng.normal(0.0, sigma, size=n_c)
    noise[:sl.start] = rng.normal(0.0, sigma, size=sl.start)
    noise[sl.stop:] = rng.normal(0.0, sigma, size=len(x) - sl.stop)
    return x + noise
