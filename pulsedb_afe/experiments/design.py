"""Experiment design: turns the study grid into conditions and builds the VirtualAFE for one
(condition, realization, subject reference). Torch-free."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..afe.reference import SubjectReference
from ..afe.virtual_afe import AFEConfig, VirtualAFE

PARAMS = ("lpf_hz", "hpf_hz", "snr_db", "fs_hz", "bits", "clip_rel")


@dataclass(frozen=True)
class Condition:
    cid: str
    param: str            # 'clean' or one of PARAMS
    level: float | int | None
    n_reps: int           # >1 only for stochastic noise


def build_conditions(study: dict, only: tuple[str, ...] | None = None) -> list[Condition]:
    """clean first, then each parameter swept ONE AT A TIME (E2), mild -> severe."""
    conds = [Condition("clean", "clean", None, 1)]
    reps = int(study["afe"]["noise_repetitions"])
    for p in PARAMS:
        if only and p not in only:
            continue
        for lv in study["grids"][p]:
            conds.append(Condition(f"{p}={lv:g}", p, lv, reps if p == "snr_db" else 1))
    return conds


def make_afe(cond: Condition, ref: SubjectReference, fs: float, study: dict, rep: int = 0,
             segment_window: np.ndarray | None = None) -> VirtualAFE:
    a = study["afe"]
    base = dict(fs_nominal=fs, analog_order=int(a["filter_order"]))
    p, lv = cond.param, cond.level
    if p == "clean":
        cfg = AFEConfig(**base)
    elif p == "lpf_hz":
        cfg = AFEConfig(analog_lp_hz=float(lv), **base)
    elif p == "hpf_hz":
        cfg = AFEConfig(analog_hp_hz=float(lv), **base)
    elif p == "snr_db":
        sigma = ref.noise_sigma(float(lv), a["noise_reference"], segment_window)
        cfg = AFEConfig(noise_sigma=sigma, noise_seed=int(a["random_seed_base"]) + rep, **base)
    elif p == "fs_hz":
        cfg = AFEConfig(fs_target=float(lv), **base)
    elif p == "bits":
        v_fs, off = ref.quant_range()
        cfg = AFEConfig(quantization_bits=int(lv), quantization_v_fs=v_fs, quantization_offset=off, **base)
    elif p == "clip_rel":
        lo, hi = ref.clip_limits(float(lv))
        cfg = AFEConfig(clip_v_min=lo, clip_v_max=hi, **base)
    else:
        raise ValueError(f"unknown parameter {p!r}")
    return VirtualAFE(cfg)


def select_queries(n_available: int, cap: int, mode: str = "even") -> np.ndarray:
    """Deterministic positions (0-based, chronological) of the query segments kept."""
    if n_available <= cap:
        return np.arange(n_available)
    if mode == "first":
        return np.arange(cap)
    if mode == "even":
        return np.unique(np.round(np.linspace(0, n_available - 1, cap)).astype(int))
    raise ValueError("query_selection must be 'even' or 'first'")
