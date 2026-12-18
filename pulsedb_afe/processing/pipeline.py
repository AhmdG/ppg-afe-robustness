"""Torch-free segment reconstruction shared by the reference runner and by
every AFE experiment (Deliveries C-E), so they can never drift apart.

    raw context --(VirtualAFE.process_context, whole context)--> degraded context
                --(sosfiltfilt on whole context, then slice)--> minmax --> model input
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .digital_filter import apply_with_context
from .minmax import minmax


@dataclass(frozen=True)
class PipelineParams:
    fs: float = 125.0
    win: int = 1250
    flank: int = 4
    tol_factor: float = 0.05
    min_left: int = 1
    min_right: int = 1
    minmax_eps: float = 1e-12


def build_context(mat, idx: int, p: PipelineParams, add_context_fn=None):
    """Returns (ctx, sl, nl, nr) or None when the segment is not eligible."""
    if add_context_fn is None:
        from ..data.add_context import add_context as add_context_fn
        extra = {"tol_factor": p.tol_factor}
    else:
        extra = {}                       # original implementation: fixed 0.05
    raw = mat.get(idx, "PPG_Record")
    t = mat.get(idx, "T")
    ctx, sl, nl, nr = add_context_fn(mat, idx, raw, t, p.fs, p.flank, **extra)
    if nl < p.min_left or nr < p.min_right:
        return None
    return ctx, sl, nl, nr


def reconstruct(ctx: np.ndarray, sl: slice, sos: np.ndarray, p: PipelineParams,
                afe=None, rng=None, seed_key=None):
    """Model input for one segment, or None (degenerate / non-finite window).
    afe=None  -> reference path. afe given -> degrade the full context first."""
    if afe is not None:
        ctx = afe.process_context(ctx, sl, rng=rng, seed_key=seed_key)
    return minmax(apply_with_context(sos, ctx, sl), eps=p.minmax_eps)
