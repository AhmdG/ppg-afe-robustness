"""Batched inference on (N, 1250) windows. Verbatim contract of identity script."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


@torch.inference_mode()
def predict(model: nn.Module, waves: np.ndarray, batch_size: int,
            device: torch.device) -> np.ndarray:
    if model.training:
        raise RuntimeError("predict() requires model.eval() (frozen network)")
    arr = np.asarray(waves, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 1250:
        raise ValueError(f"Expected (N, 1250) PPG, got {arr.shape}")
    outs = []
    for k in range(0, len(arr), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(arr[k:k + batch_size, None, :])).to(device)
        outs.append(model(x).reshape(-1).cpu().numpy())
    return np.concatenate(outs).astype(np.float64)