"""Locked per-subject reference scaling (spec v1.0: 'LOCKED reference scaling convention').

Everything relative (SNR, quantizer range, clip level) is defined against ONE clean
reference per subject, computed from that subject's UNCORRUPTED raw centre windows and
frozen before any corruption is applied. Nothing is ever re-derived from a corrupted
signal, and the convention is identical for every theta.

CONVENTION (decision to confirm before the first experiment, see CHANGES):
  mean_level : mean of all clean raw samples of the subject
  ac_rms     : sqrt(mean over windows of per-window AC variance)  (x - mean(x) per window)
  ac_peak    : 99.9th percentile of |x - mean_level|
  quant range: [0.05th, 99.95th] percentile of the clean samples (full-scale = that span)
  clip limits: mean_level +- level * ac_peak     (level 1.0 clips only the extreme 0.1 %)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .noise import reference_ac_rms, set_sigma_from_snr, window_ac_rms


@dataclass(frozen=True)
class SubjectReference:
    mean_level: float
    ac_rms: float
    ac_peak: float
    q_lo: float
    q_hi: float
    n_windows: int

    @classmethod
    def from_windows(cls, windows, peak_pct: float = 99.9,
                     range_pct: tuple[float, float] = (0.05, 99.95)) -> "SubjectReference":
        ws = [np.asarray(w, dtype=np.float64) for w in windows]
        if not ws:
            raise ValueError("need at least one clean window")
        allx = np.concatenate(ws)
        if not np.isfinite(allx).all():
            raise ValueError("non-finite samples in clean reference windows")
        m = float(allx.mean())
        lo, hi = np.percentile(allx, range_pct)
        peak = float(np.percentile(np.abs(allx - m), peak_pct))
        rms = reference_ac_rms(ws)
        if not (rms > 0 and peak > 0 and hi > lo):
            raise ValueError("degenerate clean reference (zero amplitude)")
        return cls(m, rms, peak, float(lo), float(hi), len(ws))

    def noise_sigma(self, snr_db: float, mode: str = "subject",
                    segment_window: np.ndarray | None = None) -> float:
        """sigma for SNR_added = snr_db. mode='subject': one frozen sigma for the subject;
        mode='segment': AC RMS of that segment's own clean window (literal NOISE_DEFINITION)."""
        if mode == "subject":
            return set_sigma_from_snr(self.ac_rms, snr_db)
        if mode == "segment":
            if segment_window is None:
                raise ValueError("mode='segment' needs the clean window")
            return set_sigma_from_snr(window_ac_rms(segment_window), snr_db)
        raise ValueError("noise reference mode must be 'subject' or 'segment'")

    def clip_limits(self, level: float) -> tuple[float, float]:
        if not level > 0:
            raise ValueError("clip level must be > 0")
        return self.mean_level - level * self.ac_peak, self.mean_level + level * self.ac_peak

    def quant_range(self) -> tuple[float, float]:
        """(v_fs, v_offset) covering the clean reference range exactly."""
        return self.q_hi - self.q_lo, 0.5 * (self.q_hi + self.q_lo)
