"""Port of add_context from PulseDB_v2_raw_to_model_validation.py.

Chains adjacent 10-second segments only when their T vectors join exactly:
    (next_segment_T[0] - prev_segment_T[-1]) ≈ 1/fs  (tolerance tol_factor/fs, default 0.05)

Returns (stack, sl, nleft, nright) where `stack` is the concatenation of
[nleft, center, nright] raw segments and `stack[sl]` is the center raw.
"""
from __future__ import annotations
import numpy as np


def add_context(mat, idx: int, center_raw: np.ndarray, center_t: np.ndarray,
                fs: float, flank: int, tol_factor: float = 0.05):
    left, right = [], []
    left_t = center_t
    right_t = center_t
    dt = 1.0 / fs
    tol = tol_factor * dt
    for offset in range(1, flank + 1):
        k = idx - offset
        if k < 0:
            break
        t = mat.get(k, "T")
        x = mat.get(k, "PPG_Record")
        if len(t) != len(x) or len(x) != len(center_raw) or not np.isfinite(t).all():
            break
        if abs((left_t[0] - t[-1]) - dt) > tol:
            break
        left.insert(0, x)
        left_t = t
    for offset in range(1, flank + 1):
        k = idx + offset
        if k >= mat.n:
            break
        t = mat.get(k, "T")
        x = mat.get(k, "PPG_Record")
        if len(t) != len(x) or len(x) != len(center_raw) or not np.isfinite(t).all():
            break
        if abs((t[0] - right_t[-1]) - dt) > tol:
            break
        right.append(x)
        right_t = t
    nleft, nright = len(left), len(right)
    n = len(center_raw)
    stack = np.concatenate([*left, center_raw, *right])
    return stack, slice(nleft * n, (nleft + 1) * n), nleft, nright