#!/usr/bin/env python3
"""
Train a PulseDB-derived PPG-only frozen reference BP estimator
==============================================================

Research role
-------------
This script creates the reference estimator for the AFE-sensitivity study.

It is NOT intended to develop a new BP-estimation architecture.
It takes the published PulseDB 1-D ResNet18 topology and published training
recipe, with ONE necessary input modification:

    Published PulseDB example: ECG + PPG -> ResNet18_1D  (2 input channels)
    Our study constraint:       PPG only -> ResNet18_1D  (1 input channel)

Everything downstream of the first convolution follows the published topology.

Published PulseDB training defaults reproduced here:
    - ResNet18 adapted to 1-D physiological signals
    - MSE loss
    - Adam optimizer
    - learning rate = 1e-6
    - betas = (0.9, 0.999)
    - weight decay = 0
    - batch size = 32
    - epochs = 100
    - random seed = 6

Scientific deviation from the example trainer
---------------------------------------------
The official example monitors test sets during every epoch. For this project,
the calibration-free test set is NOT used for model selection. Training runs
for a fixed number of epochs. The final frozen model is evaluated on the
VitalDB calibration-free subset only after training.

Data
----
Expected files:
    VitalDB_Train_Subset.mat
    VitalDB_CalFree_Test_Subset.mat

These are MATLAB v7.3 / HDF5 PulseDB subset files.

PulseDB Subset.Signals contains:
    channel 0 = ECG_F
    channel 1 = PPG_F
    channel 2 = ABP

This script uses ONLY channel 1 (PPG_F).

Models
------
SBP and DBP are trained as separate single-output models, matching the
PulseDB example's one-target-at-a-time training approach.

Outputs
-------
<outdir>/
    pulsedb_ppgonly_resnet18_sbp.pt
    pulsedb_ppgonly_resnet18_dbp.pt
    pulsedb_ppgonly_resnet18_sbp_last.pt
    pulsedb_ppgonly_resnet18_dbp_last.pt
    training_history.csv
    e0_predictions.csv
    e0_metrics.json
    train_config.json
    scatter_sbp.png
    scatter_dbp.png

The generated e0_predictions.csv has the same core schema used by
e1_evaluate_subject_calibration.py:
    subject
    SBP_true
    SBP_pred
    DBP_true
    DBP_pred

Example
-------
python train_pulsedb_reference_model.py \
    --train VitalDB_Train_Subset.mat \
    --test VitalDB_CalFree_Test_Subset.mat \
    --outdir results/pulsedb_ppgonly_resnet18

Quick smoke test:
python train_pulsedb_reference_model.py \
    --train VitalDB_Train_Subset.mat \
    --test VitalDB_CalFree_Test_Subset.mat \
    --outdir results/pulsedb_smoke \
    --epochs 1 \
    --max-train-segments 10000 \
    --max-test-segments 5000

Then run E1:
python e1_evaluate_subject_calibration.py \
    --predictions results/pulsedb_ppgonly_resnet18/e0_predictions.csv \
    --outdir results/e1_pulsedb_ppgonly_resnet18

Dependencies
------------
    numpy
    pandas
    h5py
    torch
    matplotlib

mat73 is optional and is used only as a fallback for decoding Subject IDs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset


# ---------------------------------------------------------------------------
# Published training defaults
# ---------------------------------------------------------------------------

SEED = 6
DEFAULT_LR = 1e-6
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 100
DEFAULT_BETAS = (0.9, 0.999)
DEFAULT_WEIGHT_DECAY = 0.0

PPG_CHANNEL = 1
EXPECTED_CHANNELS = 3
EXPECTED_SAMPLES = 1250


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Match the deterministic intent of the PulseDB training example.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# PulseDB HDF5 utilities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SignalLayout:
    shape: Tuple[int, ...]
    record_axis: int
    channel_axis: int
    sample_axis: int
    n_records: int


def infer_signal_layout(shape: Sequence[int]) -> SignalLayout:
    shape = tuple(int(x) for x in shape)

    if len(shape) != 3:
        raise ValueError(
            f"Expected 3-D PulseDB Signals dataset; got shape {shape}."
        )

    channel_axes = [i for i, n in enumerate(shape) if n == EXPECTED_CHANNELS]
    sample_axes = [i for i, n in enumerate(shape) if n == EXPECTED_SAMPLES]

    if len(channel_axes) != 1 or len(sample_axes) != 1:
        raise ValueError(
            "Could not infer PulseDB Signals axes. Expected one axis of "
            f"length {EXPECTED_CHANNELS} and one of length {EXPECTED_SAMPLES}; "
            f"got shape {shape}."
        )

    channel_axis = channel_axes[0]
    sample_axis = sample_axes[0]
    record_axis = ({0, 1, 2} - {channel_axis, sample_axis}).pop()

    return SignalLayout(
        shape=shape,
        record_axis=record_axis,
        channel_axis=channel_axis,
        sample_axis=sample_axis,
        n_records=shape[record_axis],
    )


def read_1d_numeric_dataset(ds: h5py.Dataset, expected_n: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(ds[()])
    arr = np.squeeze(arr)

    if arr.ndim != 1:
        raise ValueError(f"Expected label dataset to squeeze to 1-D; got {arr.shape}.")

    arr = arr.astype(np.float64, copy=False)

    if expected_n is not None and len(arr) != expected_n:
        raise ValueError(
            f"Label length mismatch: expected {expected_n}, got {len(arr)}."
        )

    return arr


def decode_matlab_char_dataset(ds: h5py.Dataset) -> str:
    arr = np.asarray(ds[()]).squeeze()

    if arr.dtype.kind in ("U", "S"):
        if arr.ndim == 0:
            return str(arr.item())
        return "".join(str(x) for x in arr.reshape(-1))

    if arr.dtype.kind in ("u", "i"):
        vals = arr.reshape(-1).tolist()
        try:
            return "".join(chr(int(v)) for v in vals if int(v) != 0)
        except Exception:
            return "_".join(str(int(v)) for v in vals)

    if arr.ndim == 0:
        return str(arr.item())

    return str(arr.tolist())


def load_subject_ids_h5(path: Path, expected_n: int) -> np.ndarray:
    """
    Decode MATLAB v7.3 cell-array Subject IDs.

    Falls back to mat73 if the HDF5 cell-reference decoding fails.
    """
    try:
        with h5py.File(path, "r") as f:
            if "Subset" not in f or "Subject" not in f["Subset"]:
                raise KeyError("Subset/Subject not found.")

            ds = f["Subset"]["Subject"]
            raw = ds[()]
            refs = np.asarray(raw).reshape(-1)

            if len(refs) != expected_n:
                raise ValueError(
                    f"Subject count mismatch: expected {expected_n}, got {len(refs)}."
                )

            subjects: List[str] = []
            for ref in refs:
                if isinstance(ref, h5py.Reference):
                    if not ref:
                        subjects.append("")
                    else:
                        subjects.append(decode_matlab_char_dataset(f[ref]))
                else:
                    subjects.append(str(ref))

            if len(subjects) == expected_n and any(s != "" for s in subjects):
                return np.asarray(subjects, dtype=object)

    except Exception as h5_error:
        h5_message = str(h5_error)
    else:
        h5_message = "unknown HDF5 Subject decoding failure"

    # Fallback. This may load the whole test subset, but E0 already demonstrated
    # that the VitalDB calibration-free test file is manageable on the user's setup.
    try:
        import mat73
        data = mat73.loadmat(str(path))
        arr = np.asarray(data["Subset"]["Subject"], dtype=object).squeeze()

        if arr.ndim == 0:
            arr = np.repeat(arr, expected_n)

        if len(arr) != expected_n:
            raise ValueError(
                f"mat73 Subject count mismatch: expected {expected_n}, got {len(arr)}"
            )

        out = []
        for item in arr:
            item = np.squeeze(item) if isinstance(item, np.ndarray) else item
            if isinstance(item, bytes):
                item = item.decode("utf-8", errors="replace")
            elif isinstance(item, np.ndarray) and item.ndim == 0:
                item = item.item()
            out.append(str(item))
        return np.asarray(out, dtype=object)

    except Exception as mat_error:
        raise RuntimeError(
            "Could not decode PulseDB Subject IDs.\n"
            f"HDF5 decoder error: {h5_message}\n"
            f"mat73 fallback error: {mat_error}\n"
            "Install mat73 (`pip install mat73`) or inspect the file's Subject field."
        ) from mat_error


class PulseDBH5Dataset(Dataset):
    """
    Lazy MATLAB-v7.3/HDF5 PulseDB loader.

    Each worker opens its own HDF5 file on first use. Only one PPG waveform
    and one target label are read for each sample, avoiding loading the full
    VitalDB training subset into RAM.
    """

    def __init__(
        self,
        path: Path,
        target: str,
        ppg_channel: int = PPG_CHANNEL,
        selected_indices: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.path = Path(path)
        self.target = target.upper()
        self.ppg_channel = int(ppg_channel)
        self._h5: Optional[h5py.File] = None
        self._signals: Optional[h5py.Dataset] = None
        self._labels_ds: Optional[h5py.Dataset] = None

        if self.target not in ("SBP", "DBP"):
            raise ValueError("target must be SBP or DBP")

        with h5py.File(self.path, "r") as f:
            if "Subset" not in f:
                raise KeyError(f"{self.path}: missing top-level group 'Subset'.")

            subset = f["Subset"]
            if "Signals" not in subset or self.target not in subset:
                raise KeyError(
                    f"{self.path}: expected Subset/Signals and Subset/{self.target}."
                )

            self.layout = infer_signal_layout(subset["Signals"].shape)
            labels = read_1d_numeric_dataset(
                subset[self.target],
                expected_n=self.layout.n_records,
            )

        finite_label_indices = np.flatnonzero(np.isfinite(labels)).astype(np.int64)

        if selected_indices is None:
            self.indices = finite_label_indices
        else:
            selected_indices = np.asarray(selected_indices, dtype=np.int64)
            allowed = np.zeros(self.layout.n_records, dtype=bool)
            allowed[finite_label_indices] = True
            selected_indices = selected_indices[
                (selected_indices >= 0)
                & (selected_indices < self.layout.n_records)
                & allowed[selected_indices]
            ]
            self.indices = selected_indices

        if len(self.indices) == 0:
            raise RuntimeError(f"No usable {self.target} samples in {self.path}.")

    def __len__(self) -> int:
        return len(self.indices)

    def _ensure_open(self) -> None:
        if self._h5 is not None:
            return

        self._h5 = h5py.File(self.path, "r")
        subset = self._h5["Subset"]
        self._signals = subset["Signals"]
        self._labels_ds = subset[self.target]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_signals"] = None
        state["_labels_ds"] = None
        return state

    def _read_ppg(self, record_index: int) -> np.ndarray:
        assert self._signals is not None

        idx: List[object] = [slice(None), slice(None), slice(None)]
        idx[self.layout.record_axis] = int(record_index)
        idx[self.layout.channel_axis] = self.ppg_channel
        idx[self.layout.sample_axis] = slice(None)

        ppg = np.asarray(self._signals[tuple(idx)], dtype=np.float32).squeeze()

        if ppg.ndim != 1 or len(ppg) != EXPECTED_SAMPLES:
            raise RuntimeError(
                f"Unexpected PPG slice shape {ppg.shape} for record {record_index}."
            )

        if not np.all(np.isfinite(ppg)):
            raise RuntimeError(
                f"Non-finite PPG samples found in record {record_index} of {self.path}."
            )

        return ppg

    def _read_label(self, record_index: int) -> float:
        assert self._labels_ds is not None

        shape = self._labels_ds.shape

        if len(shape) == 1:
            value = self._labels_ds[record_index]
        elif len(shape) == 2:
            if shape[0] == self.layout.n_records:
                value = self._labels_ds[record_index, 0]
            elif shape[1] == self.layout.n_records:
                value = self._labels_ds[0, record_index]
            else:
                raise RuntimeError(
                    f"Cannot index label shape {shape} with N={self.layout.n_records}."
                )
        else:
            arr = np.asarray(self._labels_ds[()]).squeeze()
            value = arr[record_index]

        return float(np.asarray(value).squeeze())

    def __getitem__(self, i: int) -> Tuple[Tensor, Tensor, int]:
        self._ensure_open()
        record_index = int(self.indices[i])

        ppg = self._read_ppg(record_index)
        label = self._read_label(record_index)

        # PPG-only: [channels=1, samples=1250]
        x = torch.from_numpy(ppg[None, :]).float()
        y = torch.tensor([label], dtype=torch.float32)

        return x, y, record_index


def choose_indices(
    n_records: int,
    max_segments: int,
    seed: int,
) -> Optional[np.ndarray]:
    if max_segments <= 0 or max_segments >= n_records:
        return None

    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(n_records, size=max_segments, replace=False)
    ).astype(np.int64)


# ---------------------------------------------------------------------------
# PulseDB 1-D ResNet18, modified only for PPG-only input
# ---------------------------------------------------------------------------

def conv3x1(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
) -> nn.Conv1d:
    return nn.Conv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        groups=1,
        bias=False,
        dilation=1,
    )


def conv1x1(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
) -> nn.Conv1d:
    return nn.Conv1d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer=nn.BatchNorm1d,
    ) -> None:
        super().__init__()
        self.conv1 = conv3x1(in_channels, out_channels, stride=stride)
        self.bn1 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x1(out_channels, out_channels, stride=1)
        self.bn2 = norm_layer(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class PulseDBResNet1D(nn.Module):
    """
    PulseDB ResNet18_1D topology.

    Difference from official released code:
        conv1 input channels = 1 (PPG only), not 2 (ECG + PPG).
    """

    def __init__(
        self,
        in_channels: int = 1,
        layers: Sequence[int] = (2, 2, 2, 2),
        num_outputs: int = 1,
        zero_init_residual: bool = False,
        norm_layer=nn.BatchNorm1d,
    ) -> None:
        super().__init__()

        self._norm_layer = norm_layer
        self.input_channels = 64

        self.conv1 = nn.Conv1d(
            in_channels,
            self.input_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = norm_layer(self.input_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, 64, layers[0])
        self.layer2 = self._make_layer(BasicBlock, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_outputs)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(
        self,
        block,
        out_channels: int,
        num_blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None

        if stride != 1 or self.input_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                conv1x1(
                    self.input_channels,
                    out_channels * block.expansion,
                    stride,
                ),
                norm_layer(out_channels * block.expansion),
            )

        layers = [
            block(
                self.input_channels,
                out_channels,
                stride,
                downsample,
                norm_layer,
            )
        ]

        self.input_channels = out_channels * block.expansion

        for _ in range(1, num_blocks):
            layers.append(
                block(
                    self.input_channels,
                    out_channels,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class Metrics:
    n: int
    mae_mmHg: float
    rmse_mmHg: float
    bias_mmHg: float
    pearson_r: float
    true_mean_mmHg: float
    true_std_mmHg: float
    pred_mean_mmHg: float
    pred_std_mmHg: float
    oracle_constant_median_mmHg: float
    oracle_constant_mae_mmHg: float


def pearson_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true[mask], dtype=float)
    yp = np.asarray(y_pred[mask], dtype=float)

    if len(yt) < 2 or np.std(yt) == 0 or np.std(yp) == 0:
        return float("nan")

    return float(np.corrcoef(yt, yp)[0, 1])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true[mask], dtype=float)
    yp = np.asarray(y_pred[mask], dtype=float)

    if len(yt) == 0:
        raise ValueError("No finite prediction/reference pairs.")

    err = yp - yt
    median = float(np.median(yt))

    return Metrics(
        n=int(len(yt)),
        mae_mmHg=float(np.mean(np.abs(err))),
        rmse_mmHg=float(np.sqrt(np.mean(err**2))),
        bias_mmHg=float(np.mean(err)),
        pearson_r=pearson_safe(yt, yp),
        true_mean_mmHg=float(np.mean(yt)),
        true_std_mmHg=float(np.std(yt)),
        pred_mean_mmHg=float(np.mean(yp)),
        pred_std_mmHg=float(np.std(yp)),
        oracle_constant_median_mmHg=median,
        oracle_constant_mae_mmHg=float(np.mean(np.abs(yt - median))),
    )


def compute_subject_macro_mae(
    subjects: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    values = []

    for subject in pd.unique(subjects):
        mask = (
            (subjects == subject)
            & np.isfinite(y_true)
            & np.isfinite(y_pred)
        )
        if np.any(mask):
            values.append(float(np.mean(np.abs(y_pred[mask] - y_true[mask]))))

    return float(np.mean(values)) if values else float("nan")


# ---------------------------------------------------------------------------
# Training / inference
# ---------------------------------------------------------------------------

def create_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=(num_workers > 0),
        generator=generator if shuffle else None,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.train()

    total_loss = 0.0
    total_n = 0

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=(amp_enabled and device.type == "cuda"),
    )

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(amp_enabled and device.type == "cuda"),
        ):
            pred = model(x)
            loss = criterion(pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        n = x.shape[0]
        total_loss += float(loss.detach().cpu()) * n
        total_n += n

    return total_loss / max(total_n, 1)


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()

    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    all_idx: List[np.ndarray] = []

    for x, y, record_idx in loader:
        x = x.to(device, non_blocking=True)

        pred = model(x).detach().cpu().numpy().reshape(-1)

        all_true.append(y.numpy().reshape(-1))
        all_pred.append(pred)
        all_idx.append(np.asarray(record_idx).reshape(-1))

    return (
        np.concatenate(all_true).astype(float),
        np.concatenate(all_pred).astype(float),
        np.concatenate(all_idx).astype(np.int64),
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    target: str,
    epoch: int,
    config: Dict,
) -> None:
    torch.save(
        {
            "target": target,
            "epoch": epoch,
            "model_class": "PulseDBResNet1D_PPG_only",
            "input_channels": 1,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        path,
    )


def train_target(
    target: str,
    train_path: Path,
    outdir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    seed: int,
    max_train_segments: int,
    amp: bool,
) -> Tuple[Path, List[Dict]]:
    print(f"\nTraining {target}")
    print("=" * (9 + len(target)))

    # Inspect record count without loading the waveforms.
    with h5py.File(train_path, "r") as f:
        layout = infer_signal_layout(f["Subset"]["Signals"].shape)

    selected = choose_indices(
        layout.n_records,
        max_train_segments,
        seed=seed,
    )

    dataset = PulseDBH5Dataset(
        train_path,
        target=target,
        ppg_channel=PPG_CHANNEL,
        selected_indices=selected,
    )

    loader = create_loader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )

    # Reset seed before each target so SBP/DBP initialization is reproducible.
    set_seed(seed)
    model = PulseDBResNet1D(in_channels=1, num_outputs=1).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=DEFAULT_BETAS,
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    criterion = nn.MSELoss()

    config = {
        "architecture": "PulseDB ResNet18_1D topology",
        "input_modification": "PPG-only: conv1 input channels changed 2 -> 1",
        "target": target,
        "seed": seed,
        "optimizer": "Adam",
        "lr": lr,
        "betas": list(DEFAULT_BETAS),
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "criterion": "MSELoss",
        "batch_size": batch_size,
        "epochs": epochs,
        "training_records": len(dataset),
        "test_used_during_training": False,
        "amp": amp,
    }

    print(f"Training records : {len(dataset):,}")
    print(f"Device           : {device}")
    print(f"Epochs           : {epochs}")
    print(f"Batch size       : {batch_size}")
    print(f"Learning rate    : {lr:g}")
    print(f"AMP              : {amp}")

    history: List[Dict] = []
    last_ckpt = outdir / f"pulsedb_ppgonly_resnet18_{target.lower()}_last.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            criterion,
            device,
            amp_enabled=amp,
        )

        elapsed = time.time() - t0

        row = {
            "target": target,
            "epoch": epoch,
            "train_mse": loss,
            "elapsed_seconds": elapsed,
        }
        history.append(row)

        print(
            f"{target} epoch {epoch:03d}/{epochs:03d} | "
            f"train MSE={loss:.4f} | {elapsed:.1f}s"
        )

        save_checkpoint(
            last_ckpt,
            model,
            optimizer,
            target,
            epoch,
            config,
        )

    final_path = outdir / f"pulsedb_ppgonly_resnet18_{target.lower()}.pt"
    save_checkpoint(
        final_path,
        model,
        optimizer,
        target,
        epochs,
        config,
    )

    print(f"Saved final {target} model: {final_path}")
    return final_path, history


def load_frozen_model(
    checkpoint_path: Path,
    device: torch.device,
) -> nn.Module:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model = PulseDBResNet1D(in_channels=1, num_outputs=1)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model


# ---------------------------------------------------------------------------
# Evaluation output
# ---------------------------------------------------------------------------

def evaluate_target(
    target: str,
    checkpoint: Path,
    test_path: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
    max_test_segments: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Metrics]:
    with h5py.File(test_path, "r") as f:
        layout = infer_signal_layout(f["Subset"]["Signals"].shape)

    selected = choose_indices(
        layout.n_records,
        max_test_segments,
        seed=seed,
    )

    dataset = PulseDBH5Dataset(
        test_path,
        target=target,
        ppg_channel=PPG_CHANNEL,
        selected_indices=selected,
    )

    loader = create_loader(
        dataset,
        batch_size=max(batch_size, 128),
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    model = load_frozen_model(checkpoint, device)
    y_true, y_pred, record_idx = predict_dataset(model, loader, device)

    return y_true, y_pred, record_idx, compute_metrics(y_true, y_pred)


def save_scatter(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.25)

    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], linestyle="--")

    ax.set_xlabel(f"Reference {target} [mmHg]")
    ax.set_ylabel(f"Predicted {target} [mmHg]")
    ax.set_title(f"Frozen PPG-only PulseDB ResNet18: {target}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_metrics(target: str, metrics: Metrics, macro_mae: float) -> None:
    print(f"\n{target} calibration-free test")
    print("-" * (len(target) + 22))
    print(f"N                         : {metrics.n}")
    print(
        f"Reference mean ± std      : "
        f"{metrics.true_mean_mmHg:.2f} ± {metrics.true_std_mmHg:.2f} mmHg"
    )
    print(
        f"Prediction mean ± std     : "
        f"{metrics.pred_mean_mmHg:.2f} ± {metrics.pred_std_mmHg:.2f} mmHg"
    )
    print(f"MAE                       : {metrics.mae_mmHg:.2f} mmHg")
    print(f"Subject-macro MAE         : {macro_mae:.2f} mmHg")
    print(f"RMSE                      : {metrics.rmse_mmHg:.2f} mmHg")
    print(f"Bias (pred - reference)   : {metrics.bias_mmHg:.2f} mmHg")
    print(f"Pearson r                 : {metrics.pearson_r:.3f}")
    print(
        f"Oracle constant baseline  : "
        f"median={metrics.oracle_constant_median_mmHg:.2f}, "
        f"MAE={metrics.oracle_constant_mae_mmHg:.2f} mmHg"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train a PPG-only PulseDB-derived ResNet18 reference model for SBP/DBP."
        )
    )

    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/pulsedb_ppgonly_resnet18"),
    )

    p.add_argument(
        "--targets",
        nargs="+",
        choices=("SBP", "DBP"),
        default=("SBP", "DBP"),
        help="Train SBP and/or DBP. Default: both.",
    )

    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument(
        "--max-train-segments",
        type=int,
        default=0,
        help="0 = all training segments. Use a small value only for smoke tests.",
    )
    p.add_argument(
        "--max-test-segments",
        type=int,
        default=0,
        help="0 = all calibration-free test segments.",
    )

    p.add_argument(
        "--amp",
        action="store_true",
        help="Enable automatic mixed precision on CUDA. Off by default.",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available.",
    )

    return p.parse_args()


def main() -> int:
    args = parse_args()

    for path in (args.train, args.test):
        if not path.exists():
            raise FileNotFoundError(path)

    args.outdir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("PulseDB PPG-only frozen reference model")
    print("======================================")
    print(f"Train file         : {args.train}")
    print(f"Test file          : {args.test}")
    print(f"Output             : {args.outdir}")
    print(f"Device             : {device}")
    print(f"Targets            : {', '.join(args.targets)}")
    print(f"Published topology : PulseDB ResNet18_1D")
    print("Input modification : 2-channel ECG+PPG -> 1-channel PPG-only")
    print("Test selection     : fixed-epoch training; no test-set model selection")

    config = {
        "train_file": str(args.train.resolve()),
        "test_file": str(args.test.resolve()),
        "outdir": str(args.outdir.resolve()),
        "targets": list(args.targets),
        "architecture": "PulseDB ResNet18_1D topology",
        "architecture_source_input_channels": 2,
        "study_input_channels": 1,
        "study_input_signal": "PPG_F only",
        "ppg_channel_index_in_Subset.Signals": PPG_CHANNEL,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "betas": list(DEFAULT_BETAS),
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "loss": "MSE",
        "num_workers": args.num_workers,
        "max_train_segments": args.max_train_segments,
        "max_test_segments": args.max_test_segments,
        "amp": args.amp,
        "device": str(device),
        "test_used_during_training": False,
    }

    (args.outdir / "train_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    checkpoints: Dict[str, Path] = {}
    history_rows: List[Dict] = []

    for target in args.targets:
        checkpoint, target_history = train_target(
            target=target,
            train_path=args.train,
            outdir=args.outdir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
            seed=args.seed,
            max_train_segments=args.max_train_segments,
            amp=args.amp,
        )
        checkpoints[target] = checkpoint
        history_rows.extend(target_history)

    pd.DataFrame(history_rows).to_csv(
        args.outdir / "training_history.csv",
        index=False,
    )

    # For the planned pipeline we require both SBP and DBP to create E1 input.
    if not {"SBP", "DBP"}.issubset(checkpoints):
        print(
            "\nTraining completed for requested target(s). "
            "Both SBP and DBP are required to produce the combined E1 CSV."
        )
        return 0

    print("\nFinal calibration-free evaluation")
    print("=================================")

    sbp_true, sbp_pred, sbp_idx, sbp_metrics = evaluate_target(
        "SBP",
        checkpoints["SBP"],
        args.test,
        device,
        args.batch_size,
        args.num_workers,
        args.seed,
        args.max_test_segments,
    )
    dbp_true, dbp_pred, dbp_idx, dbp_metrics = evaluate_target(
        "DBP",
        checkpoints["DBP"],
        args.test,
        device,
        args.batch_size,
        args.num_workers,
        args.seed,
        args.max_test_segments,
    )

    if not np.array_equal(sbp_idx, dbp_idx):
        raise RuntimeError(
            "SBP and DBP evaluation record indices differ. "
            "Use identical test selection for both targets."
        )

    if not np.allclose(sbp_true.shape, dbp_true.shape):
        raise RuntimeError("SBP and DBP evaluation lengths differ.")

    print("\nDecoding subject IDs...")
    with h5py.File(args.test, "r") as f:
        layout = infer_signal_layout(f["Subset"]["Signals"].shape)
    all_subjects = load_subject_ids_h5(args.test, expected_n=layout.n_records)
    subjects = all_subjects[sbp_idx]

    sbp_macro = compute_subject_macro_mae(subjects, sbp_true, sbp_pred)
    dbp_macro = compute_subject_macro_mae(subjects, dbp_true, dbp_pred)

    print_metrics("SBP", sbp_metrics, sbp_macro)
    print_metrics("DBP", dbp_metrics, dbp_macro)

    predictions = pd.DataFrame(
        {
            "record_index": sbp_idx,
            "subject": subjects,
            "SBP_true": sbp_true,
            "SBP_pred": sbp_pred,
            "SBP_error": sbp_pred - sbp_true,
            "DBP_true": dbp_true,
            "DBP_pred": dbp_pred,
            "DBP_error": dbp_pred - dbp_true,
        }
    )
    predictions.to_csv(
        args.outdir / "e0_predictions.csv",
        index=False,
    )

    metrics_payload = {
        "protocol": {
            "stage": "trained_reference_model_calibration_free_evaluation",
            "model": "PulseDB ResNet18_1D topology, PPG-only input",
            "network_frozen_after_training": True,
            "test_used_during_training": False,
            "evaluation_subset": str(args.test.resolve()),
        },
        "SBP": {
            "metrics": asdict(sbp_metrics),
            "subject_macro_mae_mmHg": sbp_macro,
        },
        "DBP": {
            "metrics": asdict(dbp_metrics),
            "subject_macro_mae_mmHg": dbp_macro,
        },
    }
    (args.outdir / "e0_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    save_scatter(
        args.outdir / "scatter_sbp.png",
        sbp_true,
        sbp_pred,
        "SBP",
    )
    save_scatter(
        args.outdir / "scatter_dbp.png",
        dbp_true,
        dbp_pred,
        "DBP",
    )

    print("\nSaved frozen models and evaluation artifacts:")
    for name in (
        "pulsedb_ppgonly_resnet18_sbp.pt",
        "pulsedb_ppgonly_resnet18_dbp.pt",
        "training_history.csv",
        "train_config.json",
        "e0_predictions.csv",
        "e0_metrics.json",
        "scatter_sbp.png",
        "scatter_dbp.png",
    ):
        print(f"  {args.outdir / name}")

    print(
        "\nNext: run e1_evaluate_subject_calibration.py on e0_predictions.csv. "
        "Do not start VirtualAFE until E0/E1 show that this frozen model "
        "contains useful population and within-subject BP information."
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
