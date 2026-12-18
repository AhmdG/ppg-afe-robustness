"""Configurable clipping model (spec §4.6)."""
from __future__ import annotations
import numpy as np


def clip(x: np.ndarray, v_min: float, v_max: float) -> np.ndarray:
    if not v_min < v_max:
        raise ValueError("v_min must be < v_max")
    return np.clip(np.asarray(x, dtype=np.float64), v_min, v_max)


def clip_fraction(x: np.ndarray, v_min: float, v_max: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean((x < v_min) | (x > v_max))) if x.size else 0.0
