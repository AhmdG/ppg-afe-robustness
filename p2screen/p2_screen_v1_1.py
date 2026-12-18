#!/usr/bin/env python3
"""P2-SCREEN-01: Phase-2 eligibility screening runner, v1.1. Batches 2-18 (batch 1 was screened with v1.0).

Changes from v1.0 (everything else is identical; see the diff delivered with this file):
  * D-S1 (PI decision 2026-11-19): a recording whose MATLAB v7.3 `Subj_Wins` is a scalar struct (all fields stored as plain
    datasets, no object references) holds exactly one window. One window cannot have nL>=1 and nR>=1, so under the frozen
    contract it has 0 eligible windows: status INELIGIBLE_SINGLE_WINDOW, decided from the file structure plus the identity
    and case checks (SubjectID/CaseID characters only; no waveform, timestamp or label value is read). A file mixing
    reference and plain fields is UNRESOLVED_FORMAT.
  * Batches are screened strictly in order. Before batch b, every batch 1..b-1 must have exactly one verified screen run
    with outcome COMPLETED_BATCH and a status row for each subject of that batch in screening order; the SELECTED count
    of those runs is carried forward, so the N_target stop counts cumulatively.
  * --decision-note: the PI decision note (must cite D-S1 and D-S2) is required and hashed into the manifest.
  * `reassess`: records the batch-1 re-assessment under D-S1 from a verified p2_inspect folder, in a new folder, without
    opening any recording and without touching the batch-1 outputs.

Subcommands
  dry-run  all preflight checks + a synthetic self-check of the eligibility code + gate authorization of the batch-1
           paths with an existence check (stat only). Opens and reads NO recording.
  screen   the same preflight, then screens batch 1 subject by subject, in screening order, under the frozen rules.
  verify   re-checks an existing run folder (SHA256SUMS and the audit-log hash chain). Read-only.
  atime-check  counts candidate files whose access time is at/after a run's start and checks they are the files that run
           read (stat only; prints counts, never identifiers). Read-only.

Frozen rules applied (p2_protocol_FROZEN.yaml, SHA-256 964f537d...):
  * recording paths come only from p2plan/p2_guard.RecordingGate (protocol FROZEN + hash; stage = batch 1;
    reserve and pilots refused);
  * window eligibility = the package's own Phase-1 contract: tools/phase2_data_feasibility.scan_subject (valid 1250-sample
    window, finite T and signal, chained context nL>=1 and nR>=1 at flank 4, tolerance 0.05/fs, finite chain, finite
    SegSBP and SegDBP used as a mask only) AND tools/phase2_data_feasibility.recon_pass (stored-PPG_F reconstruction
    RMSE <= 1e-3) with the default PipelineParams; IncludeFlag recorded as an audit variable only (D2);
  * subject ELIGIBLE iff >= 52 eligible windows; D12 case rule from p2plan/p2_rules.classify_case_identity;
  * stops: N_target (458) eligible subjects reached; unresolved share of the batch > 5% (p2_rules.batch_unresolved_stop,
    denominator = batch size, so the stop fires as soon as the limit is certain to be exceeded); target unreachable
    within the 880 positions; anything unexpected (exit 2).
Never overwrites: each invocation creates a new run folder (os.makedirs exist_ok=False, files opened with mode 'x').
Label values are never written, printed or used beyond the finite mask; no model, no AFE, no outcome analysis.

Exit codes: 0 batch completed (or dry run passed) without a stop rule; 10 N_target reached; 11 unresolved limit
exceeded; 12 target unreachable without the reserve; 2 refused or unexpected (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import datetime as dt
import hashlib
import importlib
import inspect
import json
import os
import platform
import re
import secrets
import tempfile
import traceback
import types

VERSION = "p2_screen/1.1"
ALLOWED_BATCHES = tuple(range(2, 19))
PRIOR_VERSIONS = ("p2_screen/1.0", "p2_screen/1.1")
DECISION_IDS = ("D-S1", "D-S2")
HERE = os.path.dirname(os.path.abspath(__file__))

# ---- values fixed by the freeze (P2_FREEZE_RECORD.md, p2_protocol_FROZEN.yaml); re-checked against the files at run time
EXPECTED = {
    "protocol_sha256": "964f537d1b94d6a99733baf9d49f41174b78015a1761fc1312ec1c604ff147a7",
    "freeze_record_sha256": "187af427119b9800b7a8fcf92d96fdeec5e49a041cd794eb3e0050313ca41c20",
    "reserve_ids_sha256": "33cec8358aeae6241fc4c3e8c387ad6310180a67bc5d096e1c3cb954eb0c835f",
    "screening_order_sha256": "e9abad346f1602351b571eb5ddb6375d2c42916a30421580dbaf59266a598bb7",
    "pilots_sha256": "fca2b0ef8aeb12f6be13ae5cfdb59aa9a2b99aab8ddb8881309e8b9a03aa9303",
    "candidate_pool_sorted_sha256": "ae7500687b80369299baad886c00dfda9593a905ddc33349b11f38e8e288cb85",
}
def _private_pilots():
    """Read the five exclusions in their protocol order from a local file."""
    path = os.environ.get("PPG_PILOTS_FILE")
    if not path:
        return ()
    with open(path, encoding="utf-8") as stream:
        values = tuple(line.strip() for line in stream if line.strip())
    if len(values) != 5 or len(set(values)) != 5 or not all(
        re.fullmatch(r"p[0-9]{6}", v) for v in values
    ):
        raise ValueError("Expected five distinct pilot identifiers")
    return values


FROZEN_RULES = {"N_target": 458, "subject_minimum_eligible_windows": 52, "maximum_unresolved_fraction": 0.05,
                "screening_batch_size": 50, "reserve_subjects": 500, "screening_pool": 880, "candidate_n": 1385,
                "pilots": _private_pilots()}
CANDIDATE_DIR_NAME = "PulseDB_Vital_phase2_candidates_1385"
FORBIDDEN_DIR_NAMES = ("PulseDB_Vital_selected", "PulseDB_Vital_selected0", "phase2_mat_files")
ID_RE = re.compile(r"^p\d{6}$")

# ---- code pinned by SHA-256 (values from the 2026-11-19 upload; p2_guard/p2_rules equal the freeze record)
EXPECTED_P2PLAN = {
    "p2_guard.py": "9b97bfbf15167bf3563b37925dd5660330cf69630419514d1b18803c0532282c",
    "p2_rules.py": "5ca83e901f1d7bd01f25b38635a21d8f52b1b6af1061fd12b98fdad507c90a53",  # public copy with anonymized comment
    "p2_case_label_check.py": "2163ecf5b932ef200796fda9a295cc942b375ba147aca872b3d536aa935d4745",
}
EXPECTED_PKG = {   # relative to the pulsedb_afe package directory
    "__init__.py": "a4cb53992521b7e5ed6d1ffb0e8cfa6ec42aa2924977cad9f08f33cb61f0c280",
    "data/subject_mat.py": "deb3dd766aca64227d83a1ff3beba21de07af307557f6cfec0d70f8f3d37501a",
    "data/add_context.py": "62fe435389ddc150661f2e47eee70d4b20a5f80f3e4c4b08a17fdf3721fccd23",
    "processing/pipeline.py": "5b900c04fcc6f6b8fe6befef0e7eea02905f2821e3d21b76ff0ea4467494a734",
    "processing/digital_filter.py": "601ee9223228b02f574145be04fb6a4bff2ce1c369613626b829afb8dd70ccb4",
    "processing/minmax.py": "14ef2dbce68f9061fc52465d67e8da130152b766412a662c8bb0762f8840aa0a",
    "tools/phase2_data_feasibility.py": "695571d9719af71f315a8ee171dbbbc76bc7eec1a26d81c2dc61739890c3488b",
    "tools/check_subject_overlap.py": "aa7792478859e6961061eb05c1643164cc4ab241cd66f44d89df2b6463c358b4",
}
PKG_CONFIGS = ("config/reference.yaml", "config/exp1_reference.yaml")

REQUIRED_FIELDS = ("T", "PPG_Record", "PPG_F", "SegSBP", "SegDBP", "SubjectID")
ALLOWED_FIELDS = frozenset(REQUIRED_FIELDS + ("CaseID", "IncludeFlag"))

ELIGIBLE = "ELIGIBLE"
INELIGIBLE_FEW = "INELIGIBLE_FEWER_THAN_MIN_WINDOWS"
INELIGIBLE_SINGLE = "INELIGIBLE_SINGLE_WINDOW"
NOT_ASSESSED = "NOT_ASSESSED"

STATUS_COLUMNS = ["batch", "position_in_batch", "screening_position", "subject_id", "normalized_id", "subjectid_in_file",
                  "file_present", "file_sha256", "status", "eligibility_state", "allocation_state", "detail",
                  "n_windows", "n_valid_signal", "n_context", "n_context_finite_chain", "n_label_finite",
                  "n_recon_checked", "n_recon_pass", "n_eligible_windows", "min_required_windows",
                  "includeflag_present", "n_include_flag", "n_eligible_with_include_flag", "n_case_ids", "case_ids"]

AUDIT_FIELDS = ("utc_time", "protocol_sha256", "code_sha256", "batch", "position", "original_id", "normalized_id",
                "file_sha256", "action", "result", "reason_codes", "prev_line_sha256")


class Refused(RuntimeError):
    """Preflight or invariant failure: nothing further is opened; returns to the PI."""


# ------------------------------------------------------------------------------------------------ small helpers
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def list_sha(seq):
    return sha_bytes(("\n".join(seq) + "\n").encode("utf-8"))


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def is_within(child, parent):
    c, p = os.path.realpath(child), os.path.realpath(parent)
    return c == p or c.startswith(p + os.sep)


def load_pinned_module(path, name, expected_sha):
    """Hash the exact bytes, then execute those same bytes (no time-of-check/time-of-use gap)."""
    with open(path, "rb") as f:
        src = f.read()
    got = sha_bytes(src)
    if got != expected_sha:
        raise Refused(f"code hash mismatch for {path}: {got} != {expected_sha}")
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


class AuditLog:
    """Append-only JSON-lines log with a SHA-256 hash chain (frozen protocol, audit_log section)."""

    def __init__(self, path, protocol_sha, code_sha):
        self.f = open(path, "x", encoding="utf-8", newline="\n")
        self.prev = "0" * 64
        self.protocol_sha, self.code_sha, self.n = protocol_sha, code_sha, 0

    def write(self, action, result, batch=None, position=None, original_id=None, normalized_id=None, file_sha256=None,
              reason_codes=()):
        rec = {"utc_time": utc(), "protocol_sha256": self.protocol_sha, "code_sha256": self.code_sha, "batch": batch,
               "position": position, "original_id": original_id, "normalized_id": normalized_id, "file_sha256": file_sha256,
               "action": action, "result": result, "reason_codes": list(reason_codes), "prev_line_sha256": self.prev}
        line = json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        self.f.write(line + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.prev = sha_bytes(line.encode("utf-8"))
        self.n += 1

    def close(self):
        self.f.close()


def verify_audit_chain(path):
    prev = "0" * 64
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            rec = json.loads(line)
            if set(rec) != set(AUDIT_FIELDS) or rec["prev_line_sha256"] != prev:
                return False, n
            prev = sha_bytes(line.encode("utf-8"))
            n += 1
    return True, n


# ------------------------------------------------------------------------------------------------ code loading
class Code:
    """Hash-pinned p2plan modules and package modules, plus the runner's own files."""

    def __init__(self, p2plan_dir, pkg_root):
        self.components = {}
        for fn, exp in EXPECTED_P2PLAN.items():
            p = os.path.join(p2plan_dir, fn)
            mod = load_pinned_module(p, f"_p2screen_{fn[:-3]}", exp)
            setattr(self, fn[:-3], mod)
            self.components[f"p2plan/{fn}"] = {"path": os.path.realpath(p), "sha256": exp}
        pkg_root = os.path.realpath(pkg_root)
        if os.path.basename(pkg_root) != "pulsedb_afe":
            raise Refused(f"--pkg-root must be the pulsedb_afe package directory, got {pkg_root}")
        for rel, exp in EXPECTED_PKG.items():
            p = os.path.join(pkg_root, rel)
            got = sha_file(p)
            if got != exp:
                raise Refused(f"package code hash mismatch for {rel}: {got} != {exp}")
            self.components[f"pulsedb_afe/{rel}"] = {"path": p, "sha256": got}
        parent = os.path.dirname(pkg_root)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        self.subject_mat = importlib.import_module("pulsedb_afe.data.subject_mat")
        self.pipeline = importlib.import_module("pulsedb_afe.processing.pipeline")
        self.digital_filter = importlib.import_module("pulsedb_afe.processing.digital_filter")
        self.feas = importlib.import_module("pulsedb_afe.tools.phase2_data_feasibility")
        self.overlap = importlib.import_module("pulsedb_afe.tools.check_subject_overlap")
        for m in (self.subject_mat, self.pipeline, self.digital_filter, self.feas, self.overlap,
                  importlib.import_module("pulsedb_afe.data.add_context"), importlib.import_module("pulsedb_afe.processing.minmax")):
            if not is_within(m.__file__, pkg_root):
                raise Refused(f"imported {m.__name__} from {m.__file__}, outside --pkg-root {pkg_root}")
            rel = os.path.relpath(os.path.realpath(m.__file__), pkg_root).replace(os.sep, "/")
            if sha_file(m.__file__) != EXPECTED_PKG.get(rel):
                raise Refused(f"loaded module {rel} differs from its pinned hash")
        for fn in (os.path.basename(__file__), "p2_screen_synth.py"):
            p = os.path.join(HERE, fn)
            self.components[f"p2screen/{fn}"] = {"path": p, "sha256": sha_file(p)}
        self.pkg_root = pkg_root
        agg = "\n".join(f"{k} {v['sha256']}" for k, v in sorted(self.components.items())) + "\n"
        self.code_sha256 = sha_bytes(agg.encode("utf-8"))


# ------------------------------------------------------------------------------------------------ eligibility
class FieldGuard:
    """SubjectMat proxy that refuses any field outside the screening allow-list."""

    def __init__(self, m):
        self._m, self.n, self.fields = m, m.n, set(m.fields)

    def get(self, i, f):
        if f not in ALLOWED_FIELDS:
            raise PermissionError(f"field {f} is not read by screening")
        return self._m.get(i, f)


def params_and_filter(code):
    p = code.pipeline.PipelineParams()
    return p, code.digital_filter.make_bandpass_sos(p.fs)


def _screen_file_multiwindow(path, code, min_windows):
    """v1.0 classification (unchanged) for files in the struct-array layout. Classify one recording. Returns a dict with status, counts and identifiers; never label values."""
    import numpy as np
    r = {"file_present": os.path.isfile(path), "file_sha256": "", "status": "", "detail": "", "subjectid_in_file": "",
         "normalized_id": ""}
    stem = os.path.splitext(os.path.basename(path))[0]
    if not r["file_present"]:
        r["status"] = "UNRESOLVED_FILE_MISSING"
        return r
    try:
        r["file_sha256"] = sha_file(path)
    except OSError as e:
        r["status"], r["detail"] = "UNRESOLVED_FILE_UNREADABLE", f"{type(e).__name__}: {e}"
        return r
    try:
        m0 = code.subject_mat.SubjectMat(path, max_cache=64)
    except Exception as e:                                     # noqa: BLE001 - any loader failure is a frozen unresolved state
        r["status"], r["detail"] = "UNRESOLVED_FILE_UNREADABLE", f"{type(e).__name__}: {e}"
        return r
    try:
        with m0:
            m = FieldGuard(m0)
            r["n_windows"] = m.n
            missing = [f for f in REQUIRED_FIELDS if f not in m.fields]
            if missing or m.n == 0:
                r["status"], r["detail"] = "UNRESOLVED_FORMAT", (f"missing fields {missing}" if missing else "no windows")
                return r
            # identity: SubjectID single-valued and equal to the filename identity (DATA-GATE-06 rule: person_id normalisation)
            sids = {code.p2_case_label_check.decode(m.get(i, "SubjectID")) for i in range(m.n)}
            r["subjectid_in_file"] = ";".join(sorted(sids))
            norm = {code.overlap.person_id(s) for s in sids}
            r["normalized_id"] = ";".join(sorted(norm))
            if len(sids) != 1 or norm != {stem}:
                r["status"], r["detail"] = "UNRESOLVED_IDENTITY_MISMATCH", f"{len(sids)} distinct SubjectID value(s)"
                return r
            # D12 case rule
            if "CaseID" in m.fields:
                cids = []
                for i in range(m.n):
                    try:
                        cids.append(code.p2_case_label_check.decode(m.get(i, "CaseID")))
                    except Exception:                          # noqa: BLE001 - unreadable identifier -> ambiguous
                        cids.append(None)
            else:
                cids = [None] * m.n
            distinct = sorted({str(c).strip() for c in cids if c is not None})
            r["n_case_ids"], r["case_ids"] = len(distinct), ";".join(distinct)
            case_class = code.p2_rules.classify_case_identity(cids)
            if case_class != code.p2_rules.SINGLE_CASE:
                r["status"] = case_class
                return r
            # window eligibility: package scan + reconstruction check, default (frozen-contract) parameters
            p, sos = params_and_filter(code)
            s = code.feas.scan_subject(m, p)
            s.pop("sbp", None)
            s.pop("dbp", None)                                 # label values discarded; only the finite mask is kept
            base = s["context"] & s["chain_finite"]
            recon = np.zeros(m.n, bool)
            idx = np.flatnonzero(base)
            for k in idx:
                recon[k] = code.feas.recon_pass(m, int(k), p, sos) is True
            elig = base & s["labels"] & recon
            r.update(n_valid_signal=int(s["valid"].sum()), n_context=int(s["context"].sum()), n_context_finite_chain=int(base.sum()),
                     n_label_finite=int(s["labels"].sum()), n_recon_checked=int(idx.size), n_recon_pass=int(recon.sum()),
                     n_eligible_windows=int(elig.sum()), min_required_windows=min_windows, includeflag_present=bool(s["has_flag"]),
                     n_include_flag=int(s["flag"].sum()) if s["has_flag"] else "",
                     n_eligible_with_include_flag=int((elig & s["flag"]).sum()) if s["has_flag"] else "")
            r["status"] = ELIGIBLE if r["n_eligible_windows"] >= min_windows else INELIGIBLE_FEW
            return r
    except Exception as e:                                     # noqa: BLE001 - frozen state for technical failures
        r["status"], r["detail"] = "UNRESOLVED_TECHNICAL", f"{type(e).__name__}: {e}"
        return r


def probe_layout(path):
    """HDF5 layout of Subj_Wins without reading any dataset value: 'REFS', 'SCALAR', 'MIXED', or None (not HDF5 / no group /
    unreadable -> handled by the v1.0 path, which assigns the frozen unresolved states)."""
    import h5py
    try:
        if not h5py.is_hdf5(path):
            return None
        with h5py.File(path, "r") as f:
            g = f.get("Subj_Wins")
            if not isinstance(g, h5py.Group):
                return None
            kinds = [h5py.check_dtype(ref=g[k].dtype) is not None for k in g.keys() if isinstance(g[k], h5py.Dataset)]
    except Exception:                                          # noqa: BLE001
        return None
    if kinds and all(kinds):
        return "REFS"
    if kinds and not any(kinds):
        return "SCALAR"
    return "MIXED"


def _screen_single_window(path, code):
    """D-S1: scalar-struct file = one window -> INELIGIBLE_SINGLE_WINDOW after identity and case checks. Reads only the
    layout and the SubjectID/CaseID characters."""
    import h5py
    import numpy as np
    stem = os.path.splitext(os.path.basename(path))[0]
    r = {"file_present": True, "file_sha256": sha_file(path), "status": "", "detail": "", "subjectid_in_file": "", "normalized_id": "",
         "n_windows": 1}
    try:
        with h5py.File(path, "r") as f:
            g = f["Subj_Wins"]
            missing = [k for k in REQUIRED_FIELDS if k not in g]
            if missing:
                r["status"], r["detail"] = "UNRESOLVED_FORMAT", f"single-window layout; missing fields {missing}"
                return r
            sid = code.p2_case_label_check.decode(np.asarray(g["SubjectID"][()]).ravel(order="F"))
            r["subjectid_in_file"] = sid
            r["normalized_id"] = code.overlap.person_id(sid)
            if r["normalized_id"] != stem:
                r["status"], r["detail"] = "UNRESOLVED_IDENTITY_MISMATCH", "single-window layout"
                return r
            cid = code.p2_case_label_check.decode(np.asarray(g["CaseID"][()]).ravel(order="F")) if "CaseID" in g else None
            case_class = code.p2_rules.classify_case_identity([cid])
            r["n_case_ids"] = 0 if cid is None else 1
            r["case_ids"] = "" if cid is None else str(cid).strip()
            if case_class != code.p2_rules.SINGLE_CASE:
                r["status"] = case_class
                return r
            samples = {k: int(np.prod(g[k].shape)) for k in ("PPG_Record", "T", "PPG_F")}
        r.update(status=INELIGIBLE_SINGLE, n_eligible_windows=0, min_required_windows=FROZEN_RULES["subject_minimum_eligible_windows"],
                 detail="D-S1: scalar-struct layout, 1 window, nL>=1 and nR>=1 impossible; samples " +
                        ",".join(f"{k}={v}" for k, v in samples.items()))
        return r
    except Exception as e:                                     # noqa: BLE001
        r["status"], r["detail"] = "UNRESOLVED_TECHNICAL", f"{type(e).__name__}: {e}"
        return r


def screen_file(path, code, min_windows):
    """v1.1 entry point: route scalar-struct (single-window) files to D-S1, mixed layouts to UNRESOLVED_FORMAT,
    everything else to the unchanged v1.0 classification."""
    if os.path.isfile(path):
        lay = probe_layout(path)
        if lay == "SCALAR":
            return _screen_single_window(path, code)
        if lay == "MIXED":
            return {"file_present": True, "file_sha256": sha_file(path), "status": "UNRESOLVED_FORMAT",
                    "detail": "Subj_Wins mixes reference and plain fields", "subjectid_in_file": "", "normalized_id": ""}
    return _screen_file_multiwindow(path, code, min_windows)


def write_scalar_struct(path, sid, case="c1234"):
    """Synthetic single-window file in the scalar-struct layout (self-check only)."""
    import h5py
    import numpy as np
    with h5py.File(path, "x") as f:
        g = f.create_group("Subj_Wins")
        g["PPG_Record"] = np.zeros((1250, 1)); g["T"] = (np.arange(1250.0) / 125).reshape(-1, 1); g["PPG_F"] = np.zeros((1250, 1))
        g["SegSBP"] = np.array([[np.nan]]); g["SegDBP"] = np.array([[np.nan]]); g["IncludeFlag"] = np.array([[1.0]])
        g["SubjectID"] = np.array([[ord(c)] for c in sid], dtype=np.uint16)
        g["CaseID"] = np.array([[ord(c)] for c in case], dtype=np.uint16)


def eligibility_state(status, rules):
    if status == NOT_ASSESSED:
        return "NOT_ASSESSED"
    if status == ELIGIBLE:
        return "ELIGIBLE"
    if status in rules.UNRESOLVED_STATES:
        return "UNRESOLVED"
    if status in (INELIGIBLE_FEW, INELIGIBLE_SINGLE, rules.EXCLUDE_MULTIPLE_CASES):
        return "INELIGIBLE"
    raise Refused(f"status {status!r} is not a defined screening state")


def self_check(code, min_windows):
    """Synthetic end-to-end check of screen_file in the current environment. No real recording involved."""
    sys.path.insert(0, HERE)
    import p2_screen_synth as S
    expect = {
        "eligible_58": (dict(n_windows=60), ELIGIBLE, 58),
        "exactly_52": (dict(n_windows=54), ELIGIBLE, 52),
        "only_51": (dict(n_windows=53), INELIGIBLE_FEW, 51),
        "gap_and_bad_ppgf": (dict(n_windows=60, gaps_before=(30,), corrupt_ppgf=(10, 11), nan_label=(20,)), ELIGIBLE, 53),
        "multi_case": (dict(n_windows=60, case_ids=["c1"] * 30 + ["c2"] * 30), code.p2_rules.EXCLUDE_MULTIPLE_CASES, None),
        "bad_case": (dict(n_windows=60, case_ids=["c1"] * 59 + ["case9"]), code.p2_rules.UNRESOLVED_CASE_IDENTITY, None),
        "wrong_id": (dict(n_windows=60, subjectid="p999999"), "UNRESOLVED_IDENTITY_MISMATCH", None),
    }
    out = {}
    with tempfile.TemporaryDirectory(prefix="p2screen_selfcheck_") as td:
        for name, (kw, want_status, want_n) in expect.items():
            sid = "p900001"
            sub = os.path.join(td, name)
            os.makedirs(sub)
            path = os.path.join(sub, sid + ".mat")
            S.write_subject_h5(path, S.make_subject(sid, **kw))
            r = screen_file(path, code, min_windows)
            ok = r["status"] == want_status and (want_n is None or r.get("n_eligible_windows") == want_n)
            out[name] = {"ok": ok, "status": r["status"], "n_eligible_windows": r.get("n_eligible_windows")}
        for name, case, want in (("single_window", "c1234", INELIGIBLE_SINGLE), ("single_window_bad_case", "x1", code.p2_rules.UNRESOLVED_CASE_IDENTITY)):
            sub = os.path.join(td, name)
            os.makedirs(sub)
            path = os.path.join(sub, "p900001.mat")
            write_scalar_struct(path, "p900001", case)
            r = screen_file(path, code, min_windows)
            out[name] = {"ok": r["status"] == want, "status": r["status"], "n_eligible_windows": r.get("n_eligible_windows")}
    if not all(v["ok"] for v in out.values()):
        raise Refused(f"synthetic self-check failed: {out}")
    return out


# ------------------------------------------------------------------------------------------------ preflight
def preflight(a, code, log_checks):
    import numpy as np
    import yaml
    chk = log_checks
    # protocol
    psha = sha_file(a.protocol)
    if not (psha == a.freeze_sha256 == EXPECTED["protocol_sha256"]):
        raise Refused(f"protocol SHA-256 {psha} / --freeze-sha256 {a.freeze_sha256} / expected {EXPECTED['protocol_sha256']} differ")
    ptxt = open(a.protocol, encoding="utf-8").read()
    if not re.search(r"^status:\s*FROZEN\s*$", ptxt, re.M):
        raise Refused("protocol status is not FROZEN")
    P = yaml.safe_load(ptxt)
    sel, el = P["selection"], P["eligibility"]
    got = {"N_target": P["planning"]["N_target"], "subject_minimum_eligible_windows": el["subject_minimum_eligible_windows"],
           "maximum_unresolved_fraction": sel["maximum_unresolved_fraction"], "screening_batch_size": sel["screening_batch_size"],
           "reserve_subjects": sel["reserve_subjects"], "screening_pool": sel["screening_pool"], "candidate_n": P["candidate_list"]["n"],
           "pilots": tuple(P["exclusions"]["pilots"])}
    if len(FROZEN_RULES["pilots"]) != 5 or got != FROZEN_RULES:
        raise Refused(f"frozen rule values differ from the runner's expectation: {got}")
    if P["allocation"]["n_reserve"] != 500 or P["allocation"]["n_screening"] != 880 or P["allocation"]["batch_size"] != 50:
        raise Refused("allocation sizes in the protocol differ")
    ph = P["allocation"]["hashes"]
    for k in ("reserve_ids_sha256", "screening_order_sha256", "pilots_sha256", "candidate_pool_sorted_sha256"):
        if ph[k] != EXPECTED[k]:
            raise Refused(f"protocol allocation hash {k} differs from the freeze record")
    chk["protocol"] = {"path": os.path.realpath(a.protocol), "sha256": psha, "status": "FROZEN", "rules": {k: (list(v) if isinstance(v, tuple) else v) for k, v in got.items()}}
    # freeze record
    rsha = sha_file(a.freeze_record)
    rtxt = open(a.freeze_record, encoding="utf-8").read()
    if rsha != EXPECTED["freeze_record_sha256"] or psha not in rtxt:
        raise Refused("freeze record hash differs or the record does not cite the protocol hash")
    chk["freeze_record"] = {"path": os.path.realpath(a.freeze_record), "sha256": rsha}
    # allocation folder (execute output)
    man_p = os.path.join(a.allocation_dir, "p2_allocation_manifest.json")
    man = json.load(open(man_p))
    if man.get("protocol_sha256") != psha or man.get("recordings_accessed") != 0 or man.get("mode") != "execute":
        raise Refused("allocation manifest does not belong to this frozen protocol execute run")
    files = {"reserve_ids.txt": "reserve_ids_sha256", "screening_order.txt": "screening_order_sha256", "pilots.txt": "pilots_sha256"}
    lists = {}
    for fn, key in files.items():
        fp = os.path.join(a.allocation_dir, fn)
        h = sha_file(fp)
        if h != ph[key] or man["hashes"].get(key) != ph[key] or man["file_sha256"].get(fn) != h:
            raise Refused(f"{fn}: hash does not match the frozen protocol / allocation manifest")
        lists[fn] = read_list(fp)
        if list_sha(lists[fn]) != h:
            raise Refused(f"{fn}: content is not in the canonical one-id-per-line form")
    reserve, order, pilots = lists["reserve_ids.txt"], lists["screening_order.txt"], lists["pilots.txt"]
    if not all(ID_RE.match(x) for x in reserve + order + pilots):
        raise Refused("an allocation identifier does not match ^p\\d{6}$")
    if len(reserve) != 500 or len(order) != 880 or len(set(reserve + order)) != 1380 or set(pilots) != set(FROZEN_RULES["pilots"]):
        raise Refused("allocation list sizes, overlap or pilots are wrong")
    if set(pilots) & set(reserve + order):
        raise Refused("pilots appear in the reserve or the screening order")
    if list_sha(sorted(reserve + order)) != ph["candidate_pool_sorted_sha256"]:
        raise Refused("reserve + screening order does not reproduce the frozen sorted candidate pool")
    chk["allocation"] = {"dir": os.path.realpath(a.allocation_dir), "manifest_sha256": sha_file(man_p),
                         "lists_sha256": {fn: ph[k] for fn, k in files.items()}, "pool_union_ok": True}
    # Exp1 frozen-algorithm record: every package file used that it lists must match
    ex = json.load(open(a.exp1_frozen))
    fa = ex.get("frozen_algorithm_files")
    if not isinstance(fa, dict) or not fa:
        raise Refused("Exp1 PROTOCOL_FROZEN.json has no frozen_algorithm_files map")
    covered, mism = [], []
    for rel, exp in EXPECTED_PKG.items():
        if rel in fa:
            (covered if fa[rel] == exp else mism).append(rel)
    if mism:
        raise Refused(f"package files differ from the Exp1 frozen record: {mism}")
    chk["exp1_frozen_record"] = {"path": os.path.realpath(a.exp1_frozen), "sha256": sha_file(a.exp1_frozen), "files_covered": covered,
                                 "files_not_in_record": [r for r in EXPECTED_PKG if r not in fa]}
    # environment
    want_np = str(P["allocation"]["numpy_version"])
    if np.__version__ != want_np:
        raise Refused(f"numpy {np.__version__} != {want_np} recorded in the frozen protocol")
    # preprocessing / context: package defaults equal the configs and the protocol text
    p, _ = params_and_filter(code)
    sig = inspect.signature(code.digital_filter.make_bandpass_sos).parameters
    filt_default = (sig["order"].default, sig["rs"].default, tuple(sig["band_hz"].default))
    for rel in PKG_CONFIGS:
        cfg = yaml.safe_load(open(os.path.join(code.pkg_root, rel)))
        pp, cx = cfg["preprocessing"], cfg["context"]
        f = pp["filter"]
        want = (float(pp["fs"]), int(pp["segment_length"]), int(cx["segments_per_side"]), float(cx["timestamp_tol_factor"]),
                int(cx["require_nl_ge"]), int(cx["require_nr_ge"]), float(pp["minmax_degenerate_threshold"]),
                (int(f["order"]), float(f["stopband_db"]), tuple(float(x) for x in f["band_hz"])), float(pp["wave_rmse_threshold"]))
        have = (p.fs, p.win, p.flank, p.tol_factor, p.min_left, p.min_right, p.minmax_eps,
                (int(filt_default[0]), float(filt_default[1]), tuple(float(x) for x in filt_default[2])), float(code.feas.WAVE_RMSE))
        if want != have or f.get("type") != "cheby2":
            raise Refused(f"{rel}: preprocessing/context {want} differ from the package defaults {have}")
        chk.setdefault("configs", {})[rel] = sha_file(os.path.join(code.pkg_root, rel))
    if not (p.win == 1250 and p.flank == 4 and p.tol_factor == 0.05 and code.feas.WAVE_RMSE == 1e-3):
        raise Refused("package parameters differ from the protocol eligibility text")
    chk["params"] = {"fs": p.fs, "win": p.win, "flank": p.flank, "tol_factor": p.tol_factor, "min_left": p.min_left,
                     "min_right": p.min_right, "minmax_eps": p.minmax_eps, "filter": list(filt_default[:2]) + [list(filt_default[2])],
                     "wave_rmse_threshold": code.feas.WAVE_RMSE}
    # recordings folder: name, never the Phase-1 or Exp1 folder; names only (no file is opened)
    rd = os.path.realpath(a.recordings_dir)
    if os.path.basename(rd) in FORBIDDEN_DIR_NAMES or os.path.basename(rd) != CANDIDATE_DIR_NAME:
        raise Refused(f"recordings dir must be {CANDIDATE_DIR_NAME}, got {rd}")
    stems = {os.path.splitext(n)[0] for n in os.listdir(rd) if n.endswith(".mat")}
    expected_stems = set(reserve) | set(order) | set(pilots)
    extra = stems - expected_stems
    if extra:
        raise Refused(f"recordings dir holds {len(extra)} identities outside the frozen candidate pool")
    chk["recordings_dir"] = {"path": rd, "n_mat": len(stems), "n_missing_from_pool": len(expected_stems - stems)}
    return {"protocol_sha256": psha, "reserve": reserve, "order": order, "pilots": pilots, "rules": got}


# ------------------------------------------------------------------------------------------------ run
def new_run_dir(out_root, batch, mode):
    name = f"p2_screen_b{batch:02d}_{mode}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}"
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=False)
    return d


def prior_screen_runs(out_root, batch):
    """Earlier `screen` runs of this batch that opened recordings, or whose outcome is unknown (no manifest)."""
    hits = []
    for n in sorted(os.listdir(out_root)):
        if not n.startswith(f"p2_screen_b{batch:02d}_screen_"):
            continue
        mp = os.path.join(out_root, n, "run_manifest.json")
        if not os.path.isfile(mp):
            hits.append(n)
            continue
        try:
            m = json.load(open(mp))
        except Exception:                                      # noqa: BLE001
            hits.append(n)
            continue
        if m.get("recordings_opened", 1) != 0:
            hits.append(n)
    return hits


def prior_batches(out_root, batch, order, bs, pool):
    """Cumulative state from batches 1..batch-1: each must have exactly one screen run that opened recordings, verify,
    end COMPLETED_BATCH, and list every subject of its batch in screening order. Returns (selected_so_far, summary)."""
    import contextlib, io
    selected, summary = 0, []
    for b in range(1, batch):
        runs = prior_screen_runs(out_root, b)
        if len(runs) != 1:
            raise Refused(f"batch {b}: expected exactly one completed screen run under {out_root}, found {len(runs)}")
        rd = os.path.join(out_root, runs[0])
        with contextlib.redirect_stdout(io.StringIO()):
            ok = verify(rd) == 0
        if not ok:
            raise Refused(f"batch {b}: run folder {runs[0]} does not verify")
        m = json.load(open(os.path.join(rd, "run_manifest.json")))
        if m.get("version") not in PRIOR_VERSIONS or m.get("mode") != "screen" or m.get("batch") != b or m.get("outcome") != "COMPLETED_BATCH":
            raise Refused(f"batch {b}: run {runs[0]} is not a completed screen run of this batch (outcome {m.get('outcome')})")
        start = (b - 1) * bs
        want = order[start:start + min(bs, pool - start)]
        with open(os.path.join(rd, "subject_status.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        if [r["subject_id"] for r in rows] != want or any(r["status"] == NOT_ASSESSED for r in rows):
            raise Refused(f"batch {b}: status rows do not match the screening order or are incomplete")
        n_sel = sum(r["allocation_state"] == "SELECTED" for r in rows)
        selected += n_sel
        summary.append({"batch": b, "run": runs[0], "manifest_sha256": sha_file(os.path.join(rd, "run_manifest.json")),
                        "version": m["version"], "n_selected": n_sel})
    return selected, summary


def write_csv(path, rows):
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STATUS_COLUMNS, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in STATUS_COLUMNS})


def finalize(run_dir, manifest):
    outs = {}
    for n in sorted(os.listdir(run_dir)):
        if n not in ("run_manifest.json", "SHA256SUMS.txt"):
            outs[n] = sha_file(os.path.join(run_dir, n))
    manifest["outputs_sha256"] = outs
    with open(os.path.join(run_dir, "run_manifest.json"), "x") as f:
        json.dump(manifest, f, indent=2, default=str)
    lines = [f"{sha_file(os.path.join(run_dir, n))}  {n}" for n in sorted(os.listdir(run_dir)) if n != "SHA256SUMS.txt"]
    with open(os.path.join(run_dir, "SHA256SUMS.txt"), "x", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def screen_batch(gate, batch_ids, batch_no, start_pos, code, rules_vals, log, prior_eligible=0, positions_after_batch=0, state=None):
    """Screen one batch in order under the stop rules. Returns (rows, outcome, stop_detail, n_opened).
    `state` (dict) receives the rows list and the open count as they are produced, so they survive an exception."""
    state = {} if state is None else state
    R = code.p2_rules
    n_target = rules_vals["N_target"]
    min_w = rules_vals["subject_minimum_eligible_windows"]
    max_frac = rules_vals["maximum_unresolved_fraction"]
    statuses = [NOT_ASSESSED] * len(batch_ids)
    rows = [{"batch": batch_no, "position_in_batch": j + 1, "screening_position": start_pos + j, "subject_id": sid,
             "status": NOT_ASSESSED, "eligibility_state": "NOT_ASSESSED", "allocation_state": "SCREENING_POOL"}
            for j, sid in enumerate(batch_ids)]
    state["rows"] = rows
    state["n_opened"] = 0
    selected = prior_eligible
    outcome, detail, n_opened = "COMPLETED_BATCH", "", 0
    rd = os.path.realpath(gate.dir)
    for j, sid in enumerate(batch_ids):
        pos = start_pos + j
        path = gate.path_for(sid)                               # AuthorizationError propagates -> unexpected stop
        if os.path.islink(path) or (os.path.exists(path) and os.path.dirname(os.path.realpath(path)) != rd):
            raise Refused(f"position {pos}: recording path is a link or resolves outside the candidate folder")
        log.write("GATE_AUTHORIZED", "ok", batch_no, pos, sid)
        r = screen_file(path, code, min_w)
        if r["file_sha256"]:
            n_opened += 1
            state["n_opened"] = n_opened
        st = r["status"]
        statuses[j] = st
        es = eligibility_state(st, R)
        if es == "ELIGIBLE":
            alloc = "SELECTED" if selected < n_target else "RESERVE_SCREENED"
            selected += alloc == "SELECTED"
        elif es == "INELIGIBLE":
            alloc = "EXCLUDED"
        else:
            alloc = "SCREENING_POOL"
        rows[j].update(r, status=st, eligibility_state=es, allocation_state=alloc)
        log.write("SCREENED", es, batch_no, pos, sid, r.get("normalized_id") or None, r["file_sha256"] or None,
                  [st] + ([r["detail"][:200]] if r.get("detail") else []))
        if selected >= n_target:
            outcome, detail = "STOP_N_TARGET_REACHED", f"{selected} eligible subjects selected (N_target {n_target})"
            break
        if R.batch_unresolved_stop(statuses, max_frac):
            n_u = sum(s in R.UNRESOLVED_STATES for s in statuses)
            outcome, detail = "STOP_UNRESOLVED_LIMIT", f"{n_u} of {len(statuses)} unresolved (> {max_frac:.0%})"
            break
    if outcome == "COMPLETED_BATCH" and selected + positions_after_batch < n_target:
        outcome = "STOP_TARGET_UNREACHABLE"
        detail = f"{selected} eligible + {positions_after_batch} remaining positions < N_target {n_target}"
    return rows, outcome, detail, n_opened


EXIT = {"REASSESSED": 0, "COMPLETED_BATCH": 0, "DRY_RUN_OK": 0, "STOP_N_TARGET_REACHED": 10, "STOP_UNRESOLVED_LIMIT": 11,
        "STOP_TARGET_UNREACHABLE": 12, "REFUSED_PREFLIGHT": 2, "STOP_UNEXPECTED": 2}


def run(a):
    import numpy as np
    if a.batch not in ALLOWED_BATCHES:
        print(f"REFUSED: this runner is restricted to batch(es) {ALLOWED_BATCHES}; got {a.batch}")
        return 2
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root):
        print(f"REFUSED: --out-root {out_root} does not exist (create it explicitly)")
        return 2
    if is_within(out_root, a.recordings_dir) or is_within(a.recordings_dir, out_root):
        print("REFUSED: --out-root and --recordings-dir must not contain each other")
        return 2
    mode = "dryrun" if a.cmd == "dry-run" else "screen"
    run_dir = new_run_dir(out_root, a.batch, mode)
    started = utc()
    manifest = {"version": VERSION, "mode": mode, "batch": a.batch, "run_dir": run_dir, "started_utc": started,
                "args": {k: v for k, v in vars(a).items()}, "recordings_opened": 0, "environment": {
                    "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(), "numpy": np.__version__}}
    checks = {}
    log = None
    rows, outcome, detail = [], "REFUSED_PREFLIGHT", ""
    gate = None
    state = {}
    try:
        code = Code(a.p2plan_dir, a.pkg_root)
        manifest["code"] = code.components
        manifest["code_sha256"] = code.code_sha256
        import scipy, h5py
        manifest["environment"].update(scipy=scipy.__version__, h5py=h5py.__version__)
        try:
            prot_sha_for_log = sha_file(a.protocol)
        except OSError:
            prot_sha_for_log = None
        log = AuditLog(os.path.join(run_dir, "audit_log.jsonl"), prot_sha_for_log, code.code_sha256)
        log.write("RUN_START", mode, a.batch)
        pf = preflight(a, code, checks)
        note = open(a.decision_note, encoding="utf-8").read()
        if not all(d in note for d in DECISION_IDS):
            raise Refused(f"decision note does not cite {DECISION_IDS}")
        checks["decision_note"] = {"path": os.path.realpath(a.decision_note), "sha256": sha_file(a.decision_note)}
        checks["self_check"] = self_check(code, pf["rules"]["subject_minimum_eligible_windows"])
        if mode == "screen":
            prior = prior_screen_runs(out_root, a.batch)
            prior = [n for n in prior if n != os.path.basename(run_dir)]
            if prior:
                raise Refused(f"batch {a.batch} was already screened (or a run's outcome is unknown) in: {prior}")
        later = [b for b in range(a.batch + 1, 19) if prior_screen_runs(out_root, b)]
        if later:
            raise Refused(f"later batch(es) {later} already have screen runs: batches must be screened in order")
        bs = pf["rules"]["screening_batch_size"]
        pool = pf["rules"]["screening_pool"]
        start = (a.batch - 1) * bs
        size = min(bs, pool - start)
        batch_ids = pf["order"][start:start + size]
        if size <= 0 or len(batch_ids) != size:
            raise Refused("batch slice has the wrong size")
        prior_selected, prior_summary = prior_batches(out_root, a.batch, pf["order"], bs, pool)
        checks["prior_batches"] = {"selected_before_this_batch": prior_selected, "runs": prior_summary}
        if prior_selected >= pf["rules"]["N_target"]:
            raise Refused("N_target was already reached by earlier batches")
        gate = code.p2_guard.RecordingGate(a.protocol, a.freeze_sha256, pf["reserve"], pf["pilots"], pf["order"], batch_ids, a.recordings_dir)
        checks["gate"] = {"stage_size": len(batch_ids), "stage_list_sha256": list_sha(batch_ids)}
        log.write("PREFLIGHT", "ok", a.batch)
        outcome = "PREFLIGHT_OK"
        if mode == "dryrun":
            rd = os.path.realpath(a.recordings_dir)
            for j, sid in enumerate(batch_ids):
                path = gate.path_for(sid)
                link = os.path.islink(path)
                present = os.path.isfile(path) and not link and os.path.dirname(os.path.realpath(path)) == rd
                rows.append({"batch": a.batch, "position_in_batch": j + 1, "screening_position": start + j + 1, "subject_id": sid,
                             "file_present": present, "status": NOT_ASSESSED, "eligibility_state": "NOT_ASSESSED",
                             "allocation_state": "SCREENING_POOL", "detail": "link" if link else ""})
                log.write("PATH_AUTHORIZED_STAT_ONLY", "present" if present else "absent_or_link", a.batch, start + j + 1, sid)
            outcome = "DRY_RUN_OK"
            detail = f"{sum(r['file_present'] for r in rows)} of {len(rows)} batch-{a.batch} files present (stat only)"
        else:
            remaining = pool - (start + size)
            rows, outcome, detail, n_opened = screen_batch(gate, batch_ids, a.batch, start + 1, code, pf["rules"], log,
                                                           prior_eligible=prior_selected, positions_after_batch=remaining, state=state)
            manifest["recordings_opened"] = n_opened
    except Exception as e:                                      # noqa: BLE001 - every failure returns to the PI
        outcome = "REFUSED_PREFLIGHT" if outcome == "REFUSED_PREFLIGHT" else "STOP_UNEXPECTED"
        detail = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        if mode == "screen" and state.get("rows"):
            rows = state["rows"]
            manifest["recordings_opened"] = state.get("n_opened", 0)
    except KeyboardInterrupt:
        outcome, detail = "STOP_UNEXPECTED", "interrupted"
        if mode == "screen" and state.get("rows"):
            rows = state["rows"]
            manifest["recordings_opened"] = state.get("n_opened", 0)
    if log is not None:
        log.write("RUN_END", outcome, a.batch, reason_codes=[detail[:300]] if detail else [])
        manifest["audit_log"] = {"lines": log.n, "last_line_sha256": log.prev}
        log.close()
    if rows:
        write_csv(os.path.join(run_dir, "subject_plan.csv" if mode == "dryrun" else "subject_status.csv"), rows)
    by_status, by_state = {}, {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_state[r["eligibility_state"]] = by_state.get(r["eligibility_state"], 0) + 1
    manifest.update(finished_utc=utc(), outcome=outcome, exit_code=EXIT.get(outcome, 2), stop_detail=detail, checks=checks,
                    counts={"n_rows": len(rows), "by_status": by_status, "by_eligibility_state": by_state,
                            "n_selected": sum(r.get("allocation_state") == "SELECTED" for r in rows),
                            "n_selected_cumulative": checks.get("prior_batches", {}).get("selected_before_this_batch", 0)
                            + sum(r.get("allocation_state") == "SELECTED" for r in rows),
                            "gate_paths_issued": len(gate.opened) if gate is not None else 0})
    finalize(run_dir, manifest)
    # console: counts only, no identifiers
    print(json.dumps({"outcome": outcome, "exit_code": manifest["exit_code"], "detail": detail, "counts": manifest["counts"],
                      "recordings_opened": manifest["recordings_opened"]}, indent=2))
    print("Run folder:", run_dir)
    return manifest["exit_code"]


def verify(run_dir):
    ok = True
    sums = os.path.join(run_dir, "SHA256SUMS.txt")
    listed = set()
    for line in open(sums):
        h, n = line.rstrip("\n").split("  ", 1)
        listed.add(n)
        good = sha_file(os.path.join(run_dir, n)) == h
        ok &= good
        print(("OK   " if good else "FAIL ") + n)
    extra = set(os.listdir(run_dir)) - listed - {"SHA256SUMS.txt"}
    if extra:
        ok = False
        print("FAIL unlisted files:", sorted(extra))
    al = os.path.join(run_dir, "audit_log.jsonl")
    if os.path.isfile(al):
        good, n = verify_audit_chain(al)
        m = json.load(open(os.path.join(run_dir, "run_manifest.json")))
        good &= m.get("audit_log", {}).get("lines") == n
        ok &= good
        print(("OK   " if good else "FAIL ") + f"audit_log hash chain ({n} lines)")
    print("VERIFIED" if ok else "VERIFICATION FAILED")
    return 0 if ok else 2


def atime_check(run_dir, recordings_dir):
    """Independent read evidence (cf. RESULTS_ADDENDUM_2 Q5): which candidate files have an access time at or after the
    run start? Uses stat only (does not change access times) and prints counts only, never identifiers. Read-only."""
    m = json.load(open(os.path.join(run_dir, "run_manifest.json")))
    start = dt.datetime.fromisoformat(m["started_utc"]).timestamp() - 1.0
    opened = set()
    for fn in ("subject_status.csv", "subject_plan.csv"):
        p = os.path.join(run_dir, fn)
        if os.path.isfile(p):
            with open(p, newline="") as f:
                opened |= {r["subject_id"] for r in csv.DictReader(f) if r.get("file_sha256")}
    rd = os.path.realpath(recordings_dir)
    recent = set()
    n = 0
    for name in os.listdir(rd):
        if name.endswith(".mat"):
            n += 1
            if os.stat(os.path.join(rd, name)).st_atime >= start:
                recent.add(name[:-4])
    res = {"files_in_folder": n, "files_read_by_this_run_per_status_csv": len(opened),
           "files_with_access_time_since_run_start": len(recent), "of_which_read_by_this_run": len(recent & opened),
           "of_which_NOT_read_by_this_run": len(recent - opened)}
    print(json.dumps(res, indent=2))
    print("ATIME CHECK OK" if not (recent - opened) else "ATIME CHECK: files outside this run were accessed since it started -> return to the PI")
    return 0 if not (recent - opened) else 2


def reassess(a):
    """D-S1 re-assessment of batch-1 UNRESOLVED subjects from a verified p2_inspect folder. Opens no recording; writes a
    new folder p2_reassess_b01_<UTC>_<hex>/ and never touches the batch-1 or inspection outputs."""
    import contextlib, io
    run_dir, insp_dir, out_root = (os.path.realpath(x) for x in (a.run_dir, a.inspection_dir, a.out_root))
    for d in (run_dir, insp_dir):
        with contextlib.redirect_stdout(io.StringIO()):
            if verify(d) != 0:
                print(f"REFUSED: {d} does not verify")
                return 2
    rm = json.load(open(os.path.join(run_dir, "run_manifest.json")))
    im = json.load(open(os.path.join(insp_dir, "run_manifest.json")))
    if not (rm.get("version") == "p2_screen/1.0" and rm.get("mode") == "screen" and rm.get("batch") == 1):
        print("REFUSED: --run-dir is not the batch-1 v1.0 screen run")
        return 2
    if not (im.get("version") == "p2_inspect/1.0" and im.get("outcome") == "INSPECTED" and os.path.realpath(im.get("source_run", "")) == run_dir
            and im.get("source_run_manifest_sha256") == sha_file(os.path.join(run_dir, "run_manifest.json"))):
        print("REFUSED: --inspection-dir is not a completed inspection of this run")
        return 2
    note = open(a.decision_note, encoding="utf-8").read()
    if "D-S1" not in note:
        print("REFUSED: decision note does not cite D-S1")
        return 2
    started = utc()
    rows = {r["subject_id"]: r for r in csv.DictReader(open(os.path.join(run_dir, "subject_status.csv"), newline=""))}
    res = json.load(open(os.path.join(insp_dir, "inspection.json")))
    out = os.path.join(out_root, f"p2_reassess_b01_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    psha = rm["checks"]["protocol"]["sha256"]
    log = AuditLog(os.path.join(out, "audit_log.jsonl"), psha, sha_file(os.path.abspath(__file__)))
    log.write("REASSESS_START", "D-S1", 1)
    table = []
    for x in res:
        sid = x.get("subject_id")
        r = rows.get(sid)
        conds = {"in_batch1_status": r is not None, "unresolved_at_screening": bool(r) and r["eligibility_state"] == "UNRESOLVED",
                 "same_file_hash": bool(r) and x.get("file_sha256") == r["file_sha256"] and x.get("file_hash_unchanged") is True,
                 "scalar_struct_one_window": x.get("layout") == "SCALAR_STRUCT_NO_REFERENCES" and x.get("n_windows_implied") == 1,
                 "identity_ok": x.get("subjectid_matches_filename") is True, "case_ok": x.get("caseid_pattern_ok") is True}
        apply_ = all(conds.values())
        new = INELIGIBLE_SINGLE if apply_ else (r["status"] if r else "")
        table.append({"batch": 1, "screening_position": r["screening_position"] if r else "", "subject_id": sid,
                      "status_at_screening": r["status"] if r else "", "status_after_reassessment": new,
                      "eligibility_state_after": "INELIGIBLE" if apply_ else (r["eligibility_state"] if r else ""),
                      "allocation_state_after": "EXCLUDED" if apply_ else (r["allocation_state"] if r else ""),
                      "rule": "D-S1" if apply_ else "not applied", "conditions": json.dumps(conds, sort_keys=True)})
        log.write("REASSESSED", new, 1, int(r["screening_position"]) if r else None, sid, None, x.get("file_sha256"),
                  ["D-S1" if apply_ else "NOT_APPLIED"])
    with open(os.path.join(out, "reassessment.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]) if table else ["subject_id"])
        w.writeheader()
        w.writerows(table)
    n_app = sum(t["rule"] == "D-S1" for t in table)
    log.write("REASSESS_END", f"{n_app} of {len(table)} reassessed", 1)
    manifest = {"version": VERSION, "mode": "reassess", "batch": 1, "started_utc": started, "finished_utc": utc(), "recordings_opened": 0,
                "source_run": run_dir, "source_run_manifest_sha256": sha_file(os.path.join(run_dir, "run_manifest.json")),
                "inspection": insp_dir, "inspection_manifest_sha256": sha_file(os.path.join(insp_dir, "run_manifest.json")),
                "decision_note": {"path": os.path.realpath(a.decision_note), "sha256": sha_file(a.decision_note)},
                "n_inspected": len(table), "n_reassessed_D_S1": n_app, "outcome": "REASSESSED", "exit_code": 0,
                "audit_log": {"lines": log.n, "last_line_sha256": log.prev},
                "note": "batch-1 subject_status.csv is unchanged; this folder is the record of the re-assessment"}
    log.close()
    finalize(out, manifest)
    print(json.dumps({"outcome": "REASSESSED", "inspected": len(table), "reassessed_D_S1": n_app,
                      "transitions": [f"{t['status_at_screening']} -> {t['status_after_reassessment']}" for t in table]}, indent=2))
    print("Run folder:", out)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dry-run", "screen"):
        s = sub.add_parser(name)
        s.add_argument("--batch", type=int, required=True)
        s.add_argument("--protocol", required=True)
        s.add_argument("--freeze-sha256", required=True)
        s.add_argument("--freeze-record", required=True)
        s.add_argument("--allocation-dir", required=True)
        s.add_argument("--exp1-frozen", required=True, help="runs/exp1/PROTOCOL_FROZEN.json")
        s.add_argument("--p2plan-dir", required=True)
        s.add_argument("--pkg-root", required=True, help="the pulsedb_afe package directory")
        s.add_argument("--recordings-dir", required=True)
        s.add_argument("--out-root", required=True)
        s.add_argument("--decision-note", required=True, help="PI decision note citing D-S1 and D-S2")
    v = sub.add_parser("verify")
    v.add_argument("--run-dir", required=True)
    r = sub.add_parser("reassess")
    for k in ("--run-dir", "--inspection-dir", "--decision-note", "--out-root"):
        r.add_argument(k, required=True)
    t = sub.add_parser("atime-check")
    t.add_argument("--run-dir", required=True)
    t.add_argument("--recordings-dir", required=True)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "verify":
        return verify(a.run_dir)
    if a.cmd == "reassess":
        return reassess(a)
    if a.cmd == "atime-check":
        return atime_check(a.run_dir, a.recordings_dir)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
