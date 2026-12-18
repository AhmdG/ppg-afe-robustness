#!/usr/bin/env python3
"""P3-EXEC-01 v1.0: Phase-3 Stage-3B execution runner for the signed 290-subject cohort.

Each cohort recording is opened ONCE, through the unchanged Phase-2 RecordingGate (P3-GATE-01 mapping, stage = the cohort),
and the package's unchanged pulsedb_afe.experiments.sweep.process_subject is called twice on it:
  study 1  frozen config/study.yaml + {afe.seed_mode: spec_literal, afe.random_seed_base: 20261201}   (first-order filters)
           conditions: clean, lpf_hz=6, hpf_hz=0.05, hpf_hz=0.25, snr_db=20 (5 realisations), fs_hz=31.25, bits=6, bits=5,
           clip_rel=0.9, clip_rel=0.8                                   -> 14 realisations x 52 windows = 728 rows
  study 2  the same + {afe.filter_order: 2}                             (second-order analog filters, the S4 implementation)
           conditions: clean, lpf_hz=6, hpf_hz=0.1, hpf_hz=0.25         ->  4 realisations x 52 windows = 208 rows
Study-2 clean predictions must equal study-1 clean predictions exactly (the clean condition bypasses the AFE); the
study-2 clean rows are then dropped and the second-order rows renamed lpf2_hz=6 / hpf2_hz=0.1 / hpf2_hz=0.25 (param
lpf2_hz / hpf2_hz). 884 rows per subject. Conditions, overrides and renaming are read from p3_protocol_FROZEN.yaml
(10fa1e49...), which is generated from Specification v3.0.
Reused unchanged and loaded by hash: p2exec/p2_execute.py (aabfaa29...: eligible_items, write_exclusive, rows_to_csv,
load_predictors, verify_run, _finalize_tree, EXPECTED_EXEC_PKG pins), p2screen/p2_screen_v1_1.py (4bcff5ce...),
p3exec/p3_gate.py (73f8067e...). Never overwrites; a new folder per invocation; console output holds counts only.

Subcommands
  dry-run   preflight + a synthetic subject through BOTH studies with the REAL models (884 rows, clean check, timing)
            + gate authorization of the 290 cohort paths (stat only). Opens NO recording.
  run       inference on the cohort; requires the signed execution-freeze note citing the SHA-256 of p3_execute.py and
            p3_analyze.py. --max-subjects N (outcome PARTIAL), --continue-from DIR.
  assemble  verifies a complete chain and writes predictions.csv + subject_reference.csv in a new folder. Opens no recording.
  verify    SHA256SUMS + audit-log hash chain of a run folder.
Exit codes: 0 complete / dry run ok / assembled; 3 partial; 2 refused or unexpected (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import copy
import csv
import hashlib
import importlib
import io
import json
import os
import re
import tempfile
import time
import traceback
import types

VERSION = "p3_execute/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
PINS = {
    "p2_execute.py": "aabfaa29fc4d63a865a046c1a13e6ba390aaeede134b6ae320a42b3ea4013165",
    "p3_gate.py": "73f8067e39c23c10d3a636db5993aa6c6a15469b350229f5c5fe48ad1597892f",
}
EXPECTED = {
    "protocol_sha256": "10fa1e496968bfde5d7f908c26b7031f250299154c1e86dcaac73e0c7a773a32",
    "cohort_manifest_sha256": "b96a7273cdd1135697a4f319419ff533aaef96b2d15f5c789097f13ddf8a1ecc",
    "selected_cohort_sha256": "6c16386d8759b24dad4c5f924f9b78cdebb44589f108fe907a4d867eb7faaeb2",
}
N_TARGET = 290
WINDOWS = 52
ROWS_S1, ROWS_S2 = 14 * WINDOWS, 4 * WINDOWS
ROWS_PER_SUBJECT = ROWS_S1 + ROWS_S2 - WINDOWS          # 884: study-2 clean rows dropped after the equality check
RUN_PREFIX = "p3_exec_run_"


class Refused(RuntimeError):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_pinned(path, name, want):
    src = open(path, "rb").read()
    if hashlib.sha256(src).hexdigest() != want:
        raise SystemExit(f"REFUSED: {os.path.basename(path)} differs from its pinned SHA-256")
    loaded = sys.modules.get(name)
    if loaded is not None and os.path.realpath(getattr(loaded, "__file__", "")) == os.path.realpath(path):
        return loaded
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def load_modules(p2exec_dir, p2screen_dir):
    E = _load_pinned(os.path.join(p2exec_dir, "p2_execute.py"), "p2_execute", PINS["p2_execute.py"])
    V = E.load_screen_module(p2screen_dir)                    # pins p2_screen_v1_1.py (4bcff5ce...)
    G = _load_pinned(os.path.join(HERE, "p3_gate.py"), "p3_gate", PINS["p3_gate.py"])
    return E, V, G


def runner_files():
    return {n: sha_file(os.path.join(HERE, n)) for n in ("p3_execute.py", "p3_analyze.py")}


def mask(s):
    return re.sub(r"p\d{6}", "p######", str(s))


# ------------------------------------------------------------------------------------------------ protocol + settings
def load_protocol(path):
    import yaml
    if sha_file(path) != EXPECTED["protocol_sha256"]:
        raise Refused("p3_protocol_FROZEN.yaml differs from the frozen value")
    txt = open(path, encoding="utf-8").read()
    if not re.search(r"^status:\s*FROZEN\s*$", txt, re.M):
        raise Refused("protocol status is not FROZEN")
    return yaml.safe_load(txt)


def _set(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d[k]
    if keys[-1] not in d and dotted != "afe.seed_mode":     # seed_mode may be absent (sweep defaults it); P2-EXEC-01 sets it too
        raise Refused(f"override key {dotted} does not exist in study.yaml")
    d[keys[-1]] = value


class Exec3:
    """Hash-pinned package modules, the two effective studies, parameters, filter and the two condition lists."""

    def __init__(self, E, code, P):
        import yaml
        self.components = {}
        for rel, exp in E.EXPECTED_EXEC_PKG.items():
            got = sha_file(os.path.join(code.pkg_root, rel))
            if got != exp:
                raise Refused(f"package file {rel} differs from its pinned hash")
            self.components[f"pulsedb_afe/{rel}"] = got
        self.sweep = importlib.import_module("pulsedb_afe.experiments.sweep")
        self.design = importlib.import_module("pulsedb_afe.experiments.design")
        for m in (self.sweep, self.design):
            rel = os.path.relpath(os.path.realpath(m.__file__), code.pkg_root).replace(os.sep, "/")
            if sha_file(m.__file__) != E.EXPECTED_EXEC_PKG.get(rel):
                raise Refused(f"loaded {rel} differs from its pinned hash")
        self.cfg = yaml.safe_load(open(os.path.join(code.pkg_root, "config", "reference.yaml")))
        base = yaml.safe_load(open(os.path.join(code.pkg_root, "config", "study.yaml")))
        cal = base["calibration"]
        checks = [(int(base["afe"]["filter_order"]), 1), (int(base["afe"]["noise_repetitions"]), int(P["noise"]["repetitions"])),
                  (int(cal["segments_per_subject"]), 1), (int(cal["max_query_segments_per_subject"]), 50),
                  (cal["query_selection"], "even"), (bool(cal["representative_calibration"]), True),
                  (int(base["metrics"]["bootstrap_repetitions"]), int(P["bootstrap"]["repetitions"])),
                  (int(base["metrics"]["bootstrap_seed"]), int(P["bootstrap"]["seed"])),
                  (int((base.get("eligibility") or {}).get("min_eligible_segments_per_subject", 0)), 0)]
        for got, want in checks:
            if got != want:
                raise Refused(f"study.yaml setting {got!r} differs from the expected {want!r}")
        ov = P["study_overrides"]
        self.study1, self.study2 = copy.deepcopy(base), copy.deepcopy(base)
        for k, v in ov["study_1_first_order"].items():
            _set(self.study1, k, v)
        for k, v in ov["study_2_second_order"].items():
            _set(self.study2, k, v)
        for st, order in ((self.study1, 1), (self.study2, 2)):
            a = st["afe"]
            if (a["seed_mode"], int(a["random_seed_base"]), int(a["filter_order"])) != ("spec_literal", int(P["noise"]["seed_base"]), order):
                raise Refused("effective study settings differ from the protocol")
        pp, cx = self.cfg["preprocessing"], self.cfg["context"]
        self.params = code.pipeline.PipelineParams(fs=pp["fs"], win=pp["segment_length"], flank=cx["segments_per_side"],
                                                   tol_factor=cx["timestamp_tol_factor"], min_left=cx["require_nl_ge"],
                                                   min_right=cx["require_nr_ge"], minmax_eps=pp["minmax_degenerate_threshold"])
        f = pp["filter"]
        self.sos = code.digital_filter.make_bandpass_sos(pp["fs"], f["order"], f["stopband_db"], f["band_hz"])
        D, reps = self.design, int(self.study1["afe"]["noise_repetitions"])
        self.rename = dict(ov["second_order_cids_renamed"])
        self.c1, self.c2 = [D.Condition("clean", "clean", None, 1)], [D.Condition("clean", "clean", None, 1)]
        for c in P["conditions"]:
            if c["cid"] == "clean":
                continue
            p, lv = c["param"], c["level"]
            cid = f"{p}={lv:g}"
            cond = D.Condition(cid, p, lv, reps if p == "snr_db" else 1)
            if c["filter_order"] == 2:
                if self.rename.get(cid) != c["cid"]:
                    raise Refused(f"second-order condition {c['cid']} is not the renaming of {cid}")
                self.c2.append(cond)
            else:
                if cid != c["cid"]:
                    raise Refused(f"condition id {c['cid']} does not follow the package convention ({cid})")
                self.c1.append(cond)
        if sum(c.n_reps for c in self.c1) * WINDOWS != ROWS_S1 or sum(c.n_reps for c in self.c2) * WINDOWS != ROWS_S2:
            raise Refused("condition sets differ from 14 + 4 realisations")
        self.cids = [c.cid for c in self.c1] + [self.rename[c.cid] for c in self.c2 if c.cid != "clean"]
        cells = [x for f in P["hypotheses"]["families"].values() for x in f["cells"]] + list(P["descriptive"])
        missing = [x["cid"] for x in cells if x["cid"] not in self.cids]
        if missing or len(self.cids) != len(P["conditions"]):
            raise Refused(f"hypothesis/descriptive cells not covered by the conditions: {missing}")


def run_subject(E, V, code, ex, predictors, path, cohort_id, expected_n):
    import numpy as np
    m0, m, items = E.eligible_items(V, code, path, cohort_id, expected_n)
    try:
        ref_rows = []
        r1, s1 = ex.sweep.process_subject(m, cohort_id, [dict(x) for x in items], ex.c1, predictors, ex.params, ex.sos,
                                          ex.study1, ref_sink=ref_rows)
        r2, s2 = ex.sweep.process_subject(m, cohort_id, [dict(x) for x in items], ex.c2, predictors, ex.params, ex.sos,
                                          ex.study2, ref_sink=None)
    finally:
        m0.close()
    if len(r1) != ROWS_S1 or len(r2) != ROWS_S2 or any(k.startswith("subject_") for k in list(s1) + list(s2)):
        raise Refused(f"process_subject returned {len(r1)} + {len(r2)} rows (expected {ROWS_S1} + {ROWS_S2})")
    key = lambda rows: [(r[4], r[5], r[6]) for r in rows if r[0] == "clean"]
    val = lambda rows: np.array([[r[10], r[11]] for r in rows if r[0] == "clean"], dtype=float)
    if key(r1) != key(r2) or not np.array_equal(val(r1), val(r2), equal_nan=True):
        raise Refused("study-2 clean predictions differ from study-1 clean predictions")
    out = list(r1)
    for r in r2:
        if r[0] == "clean":
            continue
        new = ex.rename[r[0]]
        out.append((new, new.split("=")[0]) + tuple(r[2:]))
    stats = dict(s1)
    for k, v in s2.items():
        stats[f"study2:{k}"] = v
    return out, ref_rows, stats


# ------------------------------------------------------------------------------------------------ cohort, chain
def load_cohort(V, cohort_dir, completion_record):
    with contextlib.redirect_stdout(io.StringIO()):
        if V.verify(cohort_dir) != 0:
            raise Refused("cohort record folder does not verify")
    if sha_file(os.path.join(cohort_dir, "run_manifest.json")) != EXPECTED["cohort_manifest_sha256"]:
        raise Refused("cohort record manifest differs from the signed value")
    sel_p = os.path.join(cohort_dir, "selected_cohort.txt")
    ids = V.read_list(sel_p)
    if V.list_sha(ids) != EXPECTED["selected_cohort_sha256"] or sha_file(sel_p) != EXPECTED["selected_cohort_sha256"]:
        raise Refused("selected_cohort.txt differs from the signed cohort")
    rec = open(completion_record, encoding="utf-8").read()
    if EXPECTED["selected_cohort_sha256"] not in rec or EXPECTED["cohort_manifest_sha256"] not in rec or re.search(r"\[PI[:\]]", rec):
        raise Refused("screening completion record does not cite the cohort hashes or is not signed")
    with open(os.path.join(cohort_dir, "final_status.csv"), newline="") as f:
        st = {r["subject_id"]: r for r in csv.DictReader(f)}
    info = []
    for k, sid in enumerate(ids, 1):
        r = st.get(sid)
        if r is None or r["allocation_state"] != "SELECTED" or r["eligibility_state"] != "ELIGIBLE":
            raise Refused("cohort list and final status disagree")
        info.append({"k": k, "subject_id": sid, "file_sha256": r["file_sha256"], "n_eligible_windows": int(r["n_eligible_windows"]),
                     "screening_position": int(r["screening_position"])})
    if len(ids) != N_TARGET:
        raise Refused(f"cohort has {len(ids)} subjects, expected {N_TARGET}")
    return ids, info, sha_file(completion_record)


def run_folders(out_root):
    out = []
    for d in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, d)
        if not (d.startswith(RUN_PREFIX) and os.path.isdir(p)):
            continue
        try:
            m = json.load(open(os.path.join(p, "run_manifest.json")))
            if m.get("recordings_opened", 1) == 0 and m.get("subjects_this_run", 1) == 0:
                continue
        except Exception:                                         # noqa: BLE001 - no or unreadable manifest counts
            pass
        out.append(d)
    return out


def chain_state(E, V, last, settings_sha):
    chain, d = [], last
    while d:
        if not os.path.isdir(d) or not E.verify_run(V, d):
            raise Refused(f"run folder {os.path.basename(d)} missing or does not verify")
        m = json.load(open(os.path.join(d, "run_manifest.json")))
        if m.get("version") != VERSION or m.get("mode") != "run" or m.get("settings_sha256") != settings_sha:
            raise Refused(f"run folder {os.path.basename(d)} has other code or settings")
        chain.append((d, m))
        d = m.get("continue_from")
    chain.reverse()
    done = {}
    for d, _ in chain:
        with open(os.path.join(d, "subject_progress.csv"), newline="") as f:
            for r in csv.DictReader(f):
                k = int(r["k"])
                if k in done:
                    raise Refused("a subject appears twice in the chain")
                for kind, col in (("pred", "preds_sha256"), ("ref", "ref_sha256")):
                    if sha_file(os.path.join(d, "subjects", f"{k:03d}_{kind}.csv")) != r[col]:
                        raise Refused("per-subject file differs from its recorded hash")
                done[k] = d
    return done, [d for d, _ in chain]


def settings_digest(ex, rf, models_static):
    blob = json.dumps({"study1": ex.study1, "study2": ex.study2, "c1": [c.cid for c in ex.c1], "c2": [c.cid for c in ex.c2],
                       "rename": ex.rename, "params": ex.params.__dict__, "pkg": ex.components, "runner": rf,
                       "models": models_static}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def synthetic_check(E, V, code, ex, predictors):
    """One invented subject (P2 synthetic fixture, 60 windows -> 58 eligible) through both studies with the real models."""
    import math
    sys.path.insert(0, os.path.dirname(V.__file__))
    import p2_screen_synth as Y
    with tempfile.TemporaryDirectory(prefix="p3exec_selfcheck_") as td:
        sid = "p900001"
        path = os.path.join(td, sid + ".mat")
        Y.write_subject_h5(path, Y.make_subject(sid, n_windows=60))
        t0 = time.time()
        rows, ref_rows, stats = run_subject(E, V, code, ex, predictors, path, sid, 58)
        sec = time.time() - t0
    n_nan = sum(1 for r in rows if not (isinstance(r[10], float) and math.isfinite(r[10])))
    return {"rows": len(rows), "conditions": len({r[0] for r in rows}), "nan_SBP_predictions": n_nan,
            "seconds": round(sec, 2), "clean_check": "passed", "stats": stats}


# ------------------------------------------------------------------------------------------------ main flows
def execute(a, predictor_factory=None):
    E, V, G = load_modules(a.p2exec_dir, a.p2screen_dir)
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root) or V.is_within(out_root, a.recordings_dir):
        print("REFUSED: --out-root must exist and lie outside the recordings folder"); return 2
    mode = "dryrun" if a.cmd == "dry-run" else "run"
    run_dir = os.path.join(out_root, f"p3_exec_{mode}_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(os.path.join(run_dir, "subjects"), exist_ok=False)
    manifest = {"version": VERSION, "mode": mode, "run_dir": run_dir, "started_utc": V.utc(), "args": vars(a), "recordings_opened": 0}
    checks, outcome, detail, log, progress = {}, "REFUSED_PREFLIGHT", "", None, []
    try:
        code = V.Code(a.p2plan_dir, a.pkg_root)
        P = load_protocol(a.protocol)
        psha = sha_file(a.protocol)
        rd = os.path.realpath(a.recordings_dir)
        if os.path.basename(rd) != V.CANDIDATE_DIR_NAME:
            raise Refused(f"recordings dir must be {V.CANDIDATE_DIR_NAME}")
        L = G.load_lists(V, a.order, a.allocation_dir)
        checks["lists"] = L["counts"]
        ex = Exec3(E, code, P)
        rf = runner_files()
        manifest.update(code_sha256=code.code_sha256, exec_components=ex.components, runner_files=rf,
                        pinned_modules={**PINS, "p2_screen_v1_1.py": E.EXPECTED_SCREEN_V11},
                        study_effective={"study1": ex.study1, "study2": ex.study2}, conditions=ex.cids,
                        protocol_sha256=psha)
        ids, info, crec_sha = load_cohort(V, a.cohort_record, a.completion_record)
        checks["cohort"] = {"n": len(ids), "selected_cohort_sha256": EXPECTED["selected_cohort_sha256"],
                            "cohort_manifest_sha256": EXPECTED["cohort_manifest_sha256"], "completion_record_sha256": crec_sha}
        if predictor_factory is None:
            predictors, pmeta = E.load_predictors(code, ex, a.models_dir, a.device)
        else:
            predictors, pmeta = predictor_factory(code, ex, a)
        manifest["models"] = pmeta
        settings_sha = settings_digest(ex, rf, {"fingerprints": pmeta.get("fingerprints"), "device": pmeta.get("device"),
                                                "torch": pmeta.get("torch")})
        manifest["settings_sha256"] = settings_sha
        log = V.AuditLog(os.path.join(run_dir, "audit_log.jsonl"), psha, code.code_sha256)
        log.write("EXEC_START", mode)
        checks["synthetic_subject"] = synthetic_check(E, V, code, ex, predictors)
        if checks["synthetic_subject"]["rows"] != ROWS_PER_SUBJECT or checks["synthetic_subject"]["conditions"] != len(ex.cids):
            raise Refused("synthetic subject check failed")
        gate = G.build_gate(code, a.protocol, psha, L, ids, a.recordings_dir)
        log.write("PREFLIGHT", "ok")
        outcome = "PREFLIGHT_OK"
        if mode == "dryrun":
            present = 0
            for it in info:
                p = gate.path_for(it["subject_id"])
                present += int(os.path.isfile(p) and not os.path.islink(p) and os.path.dirname(os.path.realpath(p)) == rd)
            sec = checks["synthetic_subject"]["seconds"]
            checks["estimate"] = {"seconds_per_subject_synthetic": sec, "hours_for_cohort_approx": round(sec * len(ids) / 3600, 2)}
            outcome, detail = "DRY_RUN_OK", f"{present} of {len(ids)} cohort files present (stat only)"
        else:
            note = open(a.exec_note, encoding="utf-8").read()
            if not all(h in note for h in rf.values()) or re.search(r"\[PI[:\]]", note):
                raise Refused("execution-freeze note does not cite the SHA-256 of p3_execute.py and p3_analyze.py, or is not complete")
            checks["exec_note"] = {"path": os.path.realpath(a.exec_note), "sha256": sha_file(a.exec_note)}
            existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root) if os.path.join(out_root, d) != run_dir]
            done, chain = ({}, [])
            if a.continue_from:
                done, chain = chain_state(E, V, os.path.realpath(a.continue_from), settings_sha)
            if set(existing) != set(map(os.path.realpath, chain)):
                raise Refused("other run folders exist that are not part of the --continue-from chain")
            manifest["continue_from"] = os.path.realpath(a.continue_from) if a.continue_from else None
            manifest["chain"] = [os.path.basename(d) for d in chain]
            todo = [it for it in info if it["k"] not in done]
            if a.max_subjects:
                todo = todo[:a.max_subjects]
            prog = os.path.join(run_dir, "subject_progress.csv")
            with open(prog, "x", newline="") as f:
                csv.writer(f).writerow(["k", "subject_id", "n_rows", "preds_sha256", "ref_sha256", "seconds", "failed_windows"])
            for it in todo:
                sid, k = it["subject_id"], it["k"]
                path = gate.path_for(sid)
                if os.path.islink(path) or os.path.dirname(os.path.realpath(path)) != rd:
                    raise Refused(f"cohort #{k}: recording path is a link or outside the candidate folder")
                fsha = V.sha_file(path)
                manifest["recordings_opened"] += 1
                if fsha != it["file_sha256"]:
                    raise Refused(f"cohort #{k}: recording hash differs from screening")
                t0 = time.time()
                rows, ref_rows, stats = run_subject(E, V, code, ex, predictors, path, sid, it["n_eligible_windows"])
                ps = E.write_exclusive(os.path.join(run_dir, "subjects", f"{k:03d}_pred.csv"), E.rows_to_csv(ex.sweep.COLS, rows))
                rs = E.write_exclusive(os.path.join(run_dir, "subjects", f"{k:03d}_ref.csv"),
                                       E.rows_to_csv(ex.sweep.REF_COLS, [[r[c] for c in ex.sweep.REF_COLS] for r in ref_rows]))
                nfail = sum(v for kk, v in stats.items() if "failed_window" in kk)
                with open(prog, "a", newline="") as f:
                    csv.writer(f).writerow([k, sid, len(rows), ps, rs, round(time.time() - t0, 2), nfail])
                    f.flush(); os.fsync(f.fileno())
                progress.append(k)
                log.write("SUBJECT_DONE", f"{len(rows)} rows", None, k, sid, sid, fsha, [ps])
            n_done = len(done) + len(progress)
            outcome = "COMPLETE" if n_done == len(ids) else "PARTIAL"
            detail = f"{n_done} of {len(ids)} subjects done in the chain ({len(progress)} in this run)"
    except Exception as e:                                       # noqa: BLE001 - every failure returns to the PI
        outcome = "REFUSED_PREFLIGHT" if outcome == "REFUSED_PREFLIGHT" else "STOP_UNEXPECTED"
        detail = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
    except KeyboardInterrupt:
        outcome, detail = "STOP_UNEXPECTED", "interrupted"
    if log is not None:
        log.write("EXEC_END", outcome, reason_codes=[detail[:300]] if detail else [])
        manifest["audit_log"] = {"lines": log.n, "last_line_sha256": log.prev}
        log.close()
    for leftover in os.listdir(os.path.join(run_dir, "subjects")):
        if leftover.startswith(".tmp_"):
            os.unlink(os.path.join(run_dir, "subjects", leftover))
    manifest.update(finished_utc=V.utc(), outcome=outcome, detail=detail, checks=checks, subjects_this_run=len(progress),
                    exit_code={"COMPLETE": 0, "DRY_RUN_OK": 0, "PARTIAL": 3}.get(outcome, 2))
    E._finalize_tree(V, run_dir, manifest)
    syn = checks.get("synthetic_subject") or {}
    print(json.dumps({"outcome": outcome, "exit_code": manifest["exit_code"], "detail": mask(detail),
                      "recordings_opened": manifest["recordings_opened"], "subjects_this_run": len(progress),
                      **({"synthetic_subject": {k: syn.get(k) for k in ("rows", "conditions", "nan_SBP_predictions", "seconds", "clean_check")},
                          "estimate": checks.get("estimate"), "device": (manifest.get("models") or {}).get("device"),
                          "torch": (manifest.get("models") or {}).get("torch")} if mode == "dryrun" else {})}, indent=2, default=str))
    print("Run folder:", run_dir)
    return manifest["exit_code"]


def assemble(a):
    E, V, G = load_modules(a.p2exec_dir, a.p2screen_dir)
    out_root = os.path.realpath(a.out_root)
    try:
        last = os.path.realpath(a.last_run)
        m = json.load(open(os.path.join(last, "run_manifest.json")))
        if m.get("outcome") != "COMPLETE" or m.get("version") != VERSION:
            raise Refused("the last run of the chain is not a COMPLETE p3 run")
        ids, info, crec_sha = load_cohort(V, a.cohort_record, a.completion_record)
        done, chain = chain_state(E, V, last, m["settings_sha256"])
        existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root)]
        if set(existing) != set(map(os.path.realpath, chain)):
            raise Refused("run folders exist outside the chain")
        if sorted(done) != list(range(1, len(ids) + 1)):
            raise Refused("chain does not cover every cohort subject exactly once")
    except (Refused, OSError, KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"REFUSED: {mask(e)}"); return 2
    out = os.path.join(out_root, f"p3_exec_assembled_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "predictions.csv"), "x", newline="") as fp, open(os.path.join(out, "subject_reference.csv"), "x", newline="") as fr:
        for k in range(1, len(ids) + 1):
            for kind, fh in (("pred", fp), ("ref", fr)):
                with open(os.path.join(done[k], "subjects", f"{k:03d}_{kind}.csv"), newline="") as f:
                    lines = f.read().splitlines(keepends=True)
                fh.writelines(lines if k == 1 else lines[1:])
    man = {"version": VERSION, "mode": "assemble", "created_utc": V.utc(), "recordings_opened": 0, "chain": [os.path.basename(d) for d in chain],
           "last_run_manifest_sha256": V.sha_file(os.path.join(last, "run_manifest.json")), "settings_sha256": m["settings_sha256"],
           "n_subjects": len(ids), "selected_cohort_sha256": EXPECTED["selected_cohort_sha256"], "completion_record_sha256": crec_sha,
           "outcome": "ASSEMBLED", "exit_code": 0, "predictions_sha256": V.sha_file(os.path.join(out, "predictions.csv")),
           "runner_files": m["runner_files"], "study_effective": m["study_effective"], "conditions": m["conditions"], "models": m["models"]}
    V.finalize(out, man)
    print(json.dumps({"outcome": "ASSEMBLED", "n_subjects": len(ids), "chain": man["chain"], "predictions_sha256": man["predictions_sha256"]}, indent=2))
    print("Run folder:", out)
    return 0


def main(argv=None, predictor_factory=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dry-run", "run"):
        s = sub.add_parser(name)
        for k in ("--protocol", "--order", "--allocation-dir", "--cohort-record", "--completion-record", "--p2exec-dir",
                  "--p2plan-dir", "--p2screen-dir", "--pkg-root", "--recordings-dir", "--models-dir", "--out-root"):
            s.add_argument(k, required=True)
        s.add_argument("--device", default=None)
        if name == "run":
            s.add_argument("--exec-note", required=True)
            s.add_argument("--max-subjects", type=int, default=0)
            s.add_argument("--continue-from", default="")
    s = sub.add_parser("assemble")
    for k in ("--p2exec-dir", "--p2screen-dir", "--last-run", "--cohort-record", "--completion-record", "--out-root"):
        s.add_argument(k, required=True)
    v = sub.add_parser("verify")
    for k in ("--p2exec-dir", "--p2screen-dir", "--run-dir"):
        v.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        E, V, _ = load_modules(a.p2exec_dir, a.p2screen_dir)
        ok = E.verify_run(V, a.run_dir) if os.path.isdir(os.path.join(a.run_dir, "subjects")) else (V.verify(a.run_dir) == 0)
        print("VERIFIED" if ok else "VERIFICATION FAILED")
        return 0 if ok else 2
    if a.cmd == "assemble":
        return assemble(a)
    return execute(a, predictor_factory)


if __name__ == "__main__":
    raise SystemExit(main())
