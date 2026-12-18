"""Deterministic runtime setup for the reference path (spec §2, Check B margin)."""
from __future__ import annotations
import random
import numpy as np
import torch


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available")
    return torch.device(name)


def configure_runtime(seed: int = 42, num_threads: int | None = None) -> None:
    """Seeds + float32-faithful numerics. TF32 is disabled on purpose: it would
    eat the 0.025 mmHg Check-B margin on Ampere+ GPUs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if num_threads:
        torch.set_num_threads(int(num_threads))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
