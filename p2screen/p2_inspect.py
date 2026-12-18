#!/usr/bin/env python3
"""P2-SCREEN-01 follow-up: structure-only inspection of the UNRESOLVED subjects of one completed `screen` run (v1.0).

For each subject whose status in <run-dir>/subject_status.csv is an UNRESOLVED_* state, the path is obtained through
p2plan/p2_guard.RecordingGate with the stage list = exactly those subjects (all must be in the run's batch). Before that,
the run folder must verify (SHA256SUMS + audit chain) and the full p2_screen v1.0 preflight must pass.

What is read from each file: the HDF5 layout of `Subj_Wins` (field names, shapes, dtypes, whether a field is an object-
reference array, MATLAB_class attributes) and, only for the two identifier fields SubjectID and CaseID, their characters.
NO waveform, timestamp, label or flag VALUE is read. No eligibility decision is made or changed; batch-1 outputs are not
touched. Output: a new folder p2_inspect_b01_<UTC>_<hex>/ with inspection.json, audit_log.jsonl, run_manifest.json,
SHA256SUMS.txt. Console prints counts and layouts with identifiers masked.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import os
import re
import types

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "p2_inspect/1.0"
EXPECTED_RUNNER_SHA256 = "9d49d9f342428e9498d05343271df148b2eba2416dfe386c2f88ae70600b32a6"   # p2_screen.py v1.0
ID_FIELDS = ("SubjectID", "CaseID")


def _load_runner():
    p = os.path.join(HERE, "p2_screen.py")
    src = open(p, "rb").read()
    if hashlib.sha256(src).hexdigest() != EXPECTED_RUNNER_SHA256:
        raise SystemExit("REFUSED: p2_screen.py is not v1.0 (hash mismatch)")
    loaded = sys.modules.get("p2_screen")
    if loaded is not None and os.path.realpath(getattr(loaded, "__file__", "")) == os.path.realpath(p):
        return loaded
    mod = types.ModuleType("p2_screen")
    mod.__file__ = p
    sys.modules["p2_screen"] = mod
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


def mask(s):
    return re.sub(r"p\d{6}", "p######", str(s))


def inspect_file(path, stem, decode, person_id, case_re):
    """HDF5 layout only, plus identifier characters. Never reads waveform/label/flag values."""
    import h5py
    import numpy as np
    out = {"is_hdf5": bool(h5py.is_hdf5(path))}
    if not out["is_hdf5"]:
        out["layout"] = "NOT_HDF5"
        return out
    with h5py.File(path, "r") as f:
        out["top_level_keys"] = sorted(k for k in f.keys() if k != "#refs#")
        node = f.get("Subj_Wins")
        if node is None:
            out["layout"] = "NO_SUBJ_WINS"
            return out
        out["subj_wins_kind"] = "group" if isinstance(node, h5py.Group) else type(node).__name__
        if not isinstance(node, h5py.Group):
            out["layout"] = "SUBJ_WINS_NOT_GROUP"
            return out
        fields = {}
        for k in sorted(node.keys()):
            d = node[k]
            if not isinstance(d, h5py.Dataset):
                fields[k] = {"kind": type(d).__name__}
                continue
            mc = d.attrs.get("MATLAB_class")
            fields[k] = {"shape": list(d.shape), "dtype": str(d.dtype), "is_reference": h5py.check_dtype(ref=d.dtype) is not None,
                         "matlab_class": mc.decode() if isinstance(mc, bytes) else (str(mc) if mc is not None else None)}
        out["fields"] = fields
        refs = [v.get("is_reference") for v in fields.values() if "is_reference" in v]
        if refs and all(refs):
            out["layout"] = "STRUCT_ARRAY_REFERENCES"
            shapes = {tuple(v["shape"]) for v in fields.values() if "shape" in v}
            out["n_windows_implied"] = int(np.prod(next(iter(shapes)))) if len(shapes) == 1 else None
        elif refs and not any(refs):
            out["layout"] = "SCALAR_STRUCT_NO_REFERENCES"
            out["n_windows_implied"] = 1
            sig = {k: int(np.prod(fields[k]["shape"])) for k in ("PPG_Record", "T", "PPG_F") if k in fields}
            out["samples_per_signal_field"] = sig
            ident = {}
            for k in ID_FIELDS:
                if k in fields:
                    ident[k] = decode(node[k][()].ravel(order="F"))
            if "SubjectID" in ident:
                out["subjectid_matches_filename"] = person_id(ident["SubjectID"]) == stem
            if "CaseID" in ident:
                out["caseid_pattern_ok"] = bool(case_re.match(str(ident["CaseID"]).strip()))
            out["identifiers"] = ident
        else:
            out["layout"] = "MIXED"
    return out


def main(argv=None):
    S = _load_runner()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--run-dir", "--protocol", "--freeze-sha256", "--freeze-record", "--allocation-dir", "--exp1-frozen", "--p2plan-dir",
              "--pkg-root", "--recordings-dir", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    a.batch, a.cmd = 1, "inspect"
    run_dir = os.path.realpath(a.run_dir)
    if not os.path.basename(run_dir).startswith("p2_screen_b01_screen_"):
        raise SystemExit("REFUSED: --run-dir must be a batch-1 `screen` run folder")
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = S.verify(run_dir) == 0
    if not ok:
        raise SystemExit("REFUSED: the run folder does not verify")
    rm = json.load(open(os.path.join(run_dir, "run_manifest.json")))
    if rm.get("version") != "p2_screen/1.0" or rm.get("mode") != "screen":
        raise SystemExit("REFUSED: run folder is not a p2_screen v1.0 screen run")
    rows = list(csv.DictReader(open(os.path.join(run_dir, "subject_status.csv"))))
    targets = [r["subject_id"] for r in rows if r["eligibility_state"] == "UNRESOLVED"]
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root) or S.is_within(out_root, a.recordings_dir):
        raise SystemExit("REFUSED: --out-root must exist and lie outside the recordings folder")
    out = os.path.join(out_root, f"p2_inspect_b01_{S.dt.datetime.now(S.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{S.secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    manifest = {"version": VERSION, "runner_sha256": EXPECTED_RUNNER_SHA256, "source_run": run_dir,
                "source_run_manifest_sha256": S.sha_file(os.path.join(run_dir, "run_manifest.json")), "started_utc": S.utc(),
                "n_targets": len(targets), "values_read": "HDF5 layout; SubjectID/CaseID characters only"}
    checks, results, outcome, detail = {}, [], "REFUSED_PREFLIGHT", ""
    log = None
    try:
        code = S.Code(a.p2plan_dir, a.pkg_root)
        manifest["code_sha256"] = code.code_sha256
        log = S.AuditLog(os.path.join(out, "audit_log.jsonl"), S.sha_file(a.protocol), code.code_sha256)
        log.write("INSPECT_START", f"{len(targets)} target(s)", 1)
        pf = S.preflight(a, code, checks)
        batch1 = pf["order"][:pf["rules"]["screening_batch_size"]]
        if not set(targets) <= set(batch1):
            raise S.Refused("targets are not all batch-1 subjects")
        if not targets:
            outcome, detail = "NOTHING_TO_INSPECT", "no UNRESOLVED subject in the run"
        else:
            gate = code.p2_guard.RecordingGate(a.protocol, a.freeze_sha256, pf["reserve"], pf["pilots"], pf["order"], targets, a.recordings_dir)
            log.write("PREFLIGHT", "ok", 1)
            for r in rows:
                if r["subject_id"] not in targets:
                    continue
                sid = r["subject_id"]
                path = gate.path_for(sid)
                if os.path.islink(path):
                    raise S.Refused("recording path is a link")
                fsha = S.sha_file(path)
                if fsha != r["file_sha256"]:
                    raise S.Refused("file hash differs from the one recorded at screening")
                res = inspect_file(path, sid, code.p2_case_label_check.decode, code.overlap.person_id, code.p2_rules.CASE_RE)
                res.update(subject_id=sid, screening_position=int(r["screening_position"]), status_at_screening=r["status"],
                           detail_at_screening=r["detail"], file_sha256=fsha, file_hash_unchanged=True)
                results.append(res)
                log.write("INSPECTED", res["layout"], 1, int(r["screening_position"]), sid, None, fsha, [r["status"]])
            outcome = "INSPECTED"
    except Exception as e:                                           # noqa: BLE001
        detail = f"{type(e).__name__}: {e}"
        outcome = "REFUSED_PREFLIGHT" if outcome == "REFUSED_PREFLIGHT" else "STOP_UNEXPECTED"
    if log is not None:
        log.write("INSPECT_END", outcome, 1, reason_codes=[detail[:300]] if detail else [])
        manifest["audit_log"] = {"lines": log.n, "last_line_sha256": log.prev}
        log.close()
    with open(os.path.join(out, "inspection.json"), "x") as f:
        json.dump(results, f, indent=2)
    manifest.update(finished_utc=S.utc(), outcome=outcome, detail=detail, checks=checks,
                    recordings_opened=len(results), exit_code=0 if outcome in ("INSPECTED", "NOTHING_TO_INSPECT") else 2)
    S.finalize(out, manifest)
    view = [{k: (mask(v) if isinstance(v, str) else v) for k, v in r.items() if k not in ("subject_id", "file_sha256", "identifiers")}
            for r in results]
    print(json.dumps({"outcome": outcome, "detail": mask(detail), "recordings_opened": len(results), "results": view}, indent=2))
    print("Run folder:", out)
    return manifest["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
