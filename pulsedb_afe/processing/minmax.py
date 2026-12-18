"""Per-window min-max. Verbatim port of PulseDB_v2_raw_to_model_validation.minmax."""
from __future__ import annotations
import numpy as np


def minmax(x, eps: float = 1e-12) -> np.ndarray | None:
    arr = np.asarray(x, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    scale = float(np.ptp(arr))
    if not scale > eps:
        return None
    return (arr - float(arr.min())) / scale