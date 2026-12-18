"""Synthetic fixtures for the P2 screening runner (test and self-check use only).

Everything here is invented: identifiers, waveforms, timestamps and label values. Nothing is read from a real recording.
Files are written in the MATLAB v7.3 (HDF5) layout that pulsedb_afe.data.subject_mat.SubjectMat reads: a group
`Subj_Wins` with one object-reference dataset per field; each reference points at a numeric column (char fields are
stored as uint16 character codes, as MATLAB does).
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

FS = 125.0
WIN = 1250
SENTINEL_SBP = 987.654321      # synthetic label values; tests assert they never appear in any output
SENTINEL_DBP = 876.543219


def _codes(s: str) -> np.ndarray:
    return np.array([[ord(c)] for c in s], dtype=np.uint16)


def write_subject_h5(path, fields: dict[str, list]):
    """fields: name -> list (one entry per window) of 1-D float arrays or str (stored as char codes)."""
    import h5py
    n = len(next(iter(fields.values())))
    with h5py.File(path, "x") as f:
        g = f.create_group("Subj_Wins")
        refs_grp = f.create_group("#refs#")
        k = 0
        for name, vals in fields.items():
            assert len(vals) == n
            ds = g.create_dataset(name, shape=(1, n), dtype=h5py.ref_dtype)
            for i, v in enumerate(vals):
                arr = _codes(v) if isinstance(v, str) else np.asarray(v, dtype=np.float64).reshape(-1, 1)
                d = refs_grp.create_dataset(f"r{k}", data=arr)
                k += 1
                ds[0, i] = d.ref


class _Mem:
    """Minimal in-memory stand-in for SubjectMat, used only to compute the stored PPG_F of synthetic files."""

    def __init__(self, ppg, t):
        self.n = len(ppg)
        self.fields = {"PPG_Record", "T"}
        self._d = {"PPG_Record": ppg, "T": t}

    def get(self, i, f):
        return np.asarray(self._d[f][i], dtype=np.float64)


def make_subject(subject_id: str, n_windows: int, *, seed: int = 0, case_ids=None, gaps_before=(), nan_signal=(),
                 nan_label=(), corrupt_ppgf=(), subjectid=None, drop_fields=(), include_flag=None):
    """Return a dict field -> per-window list for one synthetic subject.

    gaps_before: window indices k whose T starts 1 s later than continuity requires (breaks the chain between k-1 and k).
    nan_signal: windows whose PPG_Record contains a NaN.  nan_label: windows with NaN SegSBP.
    corrupt_ppgf: windows whose stored PPG_F is perturbed (fails the RMSE <= 1e-3 check).
    """
    from pulsedb_afe.processing.digital_filter import make_bandpass_sos
    from pulsedb_afe.processing.pipeline import PipelineParams, build_context, reconstruct

    rng = np.random.default_rng(seed)
    total = n_windows * WIN
    tt = np.arange(total) / FS
    hr = 1.0 + 0.4 * rng.random()
    sig = (np.sin(2 * np.pi * hr * tt) + 0.35 * np.sin(2 * np.pi * 2 * hr * tt + 0.7)
           + 0.2 * np.sin(2 * np.pi * 0.07 * tt) + 0.02 * rng.standard_normal(total)) * 400.0 + 2000.0
    ppg, t = [], []
    t0 = 1000.0
    for k in range(n_windows):
        if k in gaps_before:
            t0 += 1.0
        x = sig[k * WIN:(k + 1) * WIN].copy()
        if k in nan_signal:
            x[100] = np.nan
        ppg.append(x)
        t.append(t0 + np.arange(WIN) / FS)
        t0 = t[-1][-1] + 1.0 / FS
    p = PipelineParams()
    sos = make_bandpass_sos(p.fs)
    mem = _Mem(ppg, t)
    ppgf = []
    for k in range(n_windows):
        built = build_context(mem, k, p)
        y = reconstruct(built[0], built[1], sos, p) if built is not None else None
        if y is None:
            x = np.nan_to_num(ppg[k])
            y = (x - x.min()) / max(float(np.ptp(x)), 1e-9)
        y = np.asarray(y, dtype=np.float64).copy()
        if k in corrupt_ppgf:
            y = y + 0.01
        ppgf.append(y)
    cids = case_ids if case_ids is not None else ["c1234"] * n_windows
    sid = subjectid if subjectid is not None else subject_id
    fields = {
        "PPG_Record": ppg, "T": t, "PPG_F": ppgf,
        "SegSBP": [np.array([np.nan if k in nan_label else SENTINEL_SBP]) for k in range(n_windows)],
        "SegDBP": [np.array([SENTINEL_DBP]) for _ in range(n_windows)],
        "IncludeFlag": [np.array([1.0 if include_flag is None else include_flag[k]]) for k in range(n_windows)],
        "SubjectID": [sid] * n_windows,
        "CaseID": list(cids),
    }
    for f in drop_fields:
        fields.pop(f, None)
    return fields


# ------------------------------------------------------------------ synthetic allocation, protocol and freeze record
def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    with open(p, "rb") as f:
        return sha_bytes(f.read())


def render(seq):
    return "\n".join(seq) + "\n"


def synthetic_candidates(pilots):
    pool = [f"p{n:06d}" for n in range(900000, 999999) if f"p{n:06d}" not in pilots][:1380]
    return list(pilots) + pool


def build_world(root, real_protocol_path, p2_allocate, *, batch1_specs=None, placeholder_others=True):
    """Create a complete synthetic world under `root`:
       protocol (copy of the frozen text with synthetic allocation hashes), freeze record, allocation folder,
       Exp1 frozen-file record, recordings folder named like the real candidate folder.
    batch1_specs: optional {position_in_batch (0-based): make_subject kwargs}; defaults give an ELIGIBLE subject.
    Returns a dict with all paths, the lists and the synthetic hashes."""
    os.makedirs(root, exist_ok=False)
    pilots = tuple(p2_allocate.PILOTS)
    ids = synthetic_candidates(pilots)
    a = p2_allocate.prepare(ids)
    hashes = a["hashes"]
    alloc_dir = os.path.join(root, "p2_allocation_execute_SYNTHETIC")
    os.makedirs(alloc_dir)
    for name, seq in (("reserve_ids.txt", a["reserve"]), ("screening_order.txt", a["screening"]), ("pilots.txt", sorted(pilots))):
        with open(os.path.join(alloc_dir, name), "x", newline="\n") as f:
            f.write(render(seq))
    real = open(real_protocol_path, encoding="utf-8").read()
    real_h = {}
    import yaml
    real_h = yaml.safe_load(real)["allocation"]["hashes"]
    txt = real
    for k, v in real_h.items():
        assert txt.count(v) == 1, k
        txt = txt.replace(v, hashes[k])
    prot = os.path.join(root, "p2_protocol_FROZEN.yaml")
    with open(prot, "x", encoding="utf-8", newline="") as f:
        f.write(txt)
    psha = sha_file(prot)
    manifest = {"version": "p2_allocate/1.1", "mode": "execute", "hashes": hashes, "protocol_sha256": psha, "recordings_accessed": 0,
                "numpy_version": np.__version__, "seed": 20261116,
                "file_sha256": {n: sha_file(os.path.join(alloc_dir, n)) for n in ("reserve_ids.txt", "screening_order.txt", "pilots.txt")}}
    with open(os.path.join(alloc_dir, "p2_allocation_manifest.json"), "x") as f:
        json.dump(manifest, f, indent=2)
    rec = os.path.join(root, "P2_FREEZE_RECORD.md")
    with open(rec, "x") as f:
        f.write(f"# synthetic freeze record\nstatus: FROZEN\nSHA-256 of the frozen protocol: {psha}\n")
    rec_sha = sha_file(rec)
    recdir = os.path.join(root, "PulseDB_Vital_phase2_candidates_1385")
    os.makedirs(recdir)
    batch1 = a["batches"][0]
    specs = batch1_specs or {}
    for j, sid in enumerate(batch1):
        kw = dict(n_windows=60, seed=j)
        kw.update(specs.get(j, {}))
        if kw.pop("missing", False):
            continue
        if kw.pop("garbage", False):
            with open(os.path.join(recdir, sid + ".mat"), "xb") as f:
                f.write(b"not a mat file")
            continue
        write_subject_h5(os.path.join(recdir, sid + ".mat"), make_subject(sid, **kw))
    if placeholder_others:
        for sid in list(a["reserve"]) + list(pilots) + [x for b in a["batches"][1:] for x in b]:
            with open(os.path.join(recdir, sid + ".mat"), "xb") as f:
                f.write(b"PLACEHOLDER - must never be opened")
    return {"root": root, "protocol": prot, "protocol_sha256": psha, "freeze_record": rec, "freeze_record_sha256": rec_sha,
            "allocation_dir": alloc_dir, "recordings_dir": recdir, "hashes": hashes, "reserve": a["reserve"],
            "screening": a["screening"], "batches": a["batches"], "pilots": list(pilots)}
