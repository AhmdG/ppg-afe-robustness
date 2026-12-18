"""Load frozen PulseDB ResNet18 with strict schema + SHA256 fingerprint."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .resnet18_architecture import PulseDBResNet1D


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen(target: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    if target not in ("SBP", "DBP"):
        raise ValueError(f"target must be 'SBP' or 'DBP', got {target!r}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError(f"{Path(ckpt_path).name}: checkpoint is not a dict")
    if ck.get("input_channels") != 1:
        raise ValueError(f"{Path(ckpt_path).name}: input_channels != 1")
    if "state_dict" not in ck:
        raise ValueError(f"{Path(ckpt_path).name}: missing 'state_dict'")
    model = PulseDBResNet1D(in_channels=1, num_outputs=1)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def fingerprint(target: str, ckpt_path: Path) -> dict[str, Any]:
    return {"target": target, "path": str(ckpt_path), "sha256": sha256(ckpt_path)}