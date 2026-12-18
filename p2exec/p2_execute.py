#!/usr/bin/env python3
"""P2-EXEC-01: Phase-2 confirmatory execution runner (v1.0) for the signed 458-subject cohort.

The frozen Phase-2 execution plan (37 conditions, 5 noise realizations for SNR, both frozen models) is run on the
selected cohort with the package's own, unchanged code:
  pulsedb_afe.experiments.sweep.process_subject  (locked reference, calibration/queries, AFE, digital chain, models)
  pulsedb_afe.experiments.design.build_conditions, models.checkpoint_loader/predict/runtime/identity.
What is new here is only the orchestration required by the Phase-2 governance:
  * recording paths come only from p2plan/p2_guard.RecordingGate with the stage list = the signed cohort;
  * the cohort comes from a verified p2_cohort_record folder whose selected_cohort.txt hash equals the signed value;
  * each subject's file must still have the SHA-256 recorded at screening, and its eligible windows are re-derived with
    the screening code (same package functions); the count must equal the screening count, else the run stops;
  * labels: SegSBP / SegDBP of the recording (decision D4), only for the eligible windows;
  * noise seed: Specification v2.0 spec_literal crc32 of the cohort ID (protocol noise_seed_mode; PI decision D-E2);
  * study settings: the frozen package config/study.yaml with ONE override, afe.seed_mode = spec_literal; every value is
    cross-checked against the frozen protocol;
  * never overwrites: every invocation writes a new folder; per-subject result files are created exclusively; an
    interrupted run is continued by a NEW folder (--continue-from); `assemble` combines a complete chain into one new
    folder with predictions.csv for the frozen analysis (p2_analyze.py).

Subcommands
  dry-run   preflight + model identity + a synthetic subject through the REAL models (timing estimate) + gate
            authorization of the cohort paths (stat only). Opens NO recording.
  run       inference on the cohort (requires the signed execution-freeze note citing this file's and p2_analyze.py's
            SHA-256). Options: --max-subjects N (stop after N new subjects, outcome PARTIAL), --continue-from DIR.
  assemble  verify a complete chain and write predictions.csv + subject_reference.csv in a new folder. Opens no recording.
Exit codes: 0 complete / dry run ok / assembled; 3 partial (continue later); 2 refused or unexpected (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import copy
import csv
import hashlib
import importlib
import json
import os
import re
import tempfile
import time
import traceback
import types

VERSION = "p2_execute/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED_SCREEN_V11 = "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657"
EXPECTED = {
    "selected_cohort_sha256": "fbc45cacbcbc8df32d307f55d1bf1b82e73e0335c037b5c3742c538fcfd4c90b",
    "completion_record_sha256": "e01f1b456aa0a48f867b3cd853b3f357f71cb23f72fc604c824b8b6dab6365d1",
    "model_SBP": "2b047a8527f393cd2d694fe5dc8d7e7605f1cfc5e04a791b8fdddd4ba90ae37b",
    "model_DBP": "088b68e3fa0ed0cdd8f0ccaa0df4c09cc5881f6c9e34b5c6ab007bec28cbe520",
}
EXPECTED_EXEC_PKG = {          # relative to the pulsedb_afe package directory (values from the 2026-11-19 upload)
    "experiments/sweep.py": "c50238ac008e8b2cd611bd46ec93c5f442b104b981fcdca581f85697ed74fa52",
    "experiments/design.py": "fc196e02806fcd693c3614829354afd48b724e62ccf9dc5cd566a3f6d0b8c50f",
    "afe/analog_filters.py": "cb2951b3b56fe2f3f0e869b7884b2a534456c285d6990e005258e855925fb305",
    "afe/clipping.py": "11d6bc73089854ab1f88b1ed8a604c16f5fc557bb550a2b5aa4a4870e5f3597c",
    "afe/noise.py": "b44714975e4827c947a7db39bf6391361bae55525350ca505532a5f226abd4b7",
    "afe/quantization.py": "a6daeb90562745996333ba57305ae308410b5f02cfa4d0ce2e6b4f2fa1b3432e",
    "afe/reference.py": "17541ad18b10dc481b538868cd0d7ba92ff77992f8f0011c87aa24bde7674e59",
    "afe/sampling.py": "691dd4497d8b2899e28462696f055b73d548508ce9eca3fa8472750ec2210d91",
    "afe/virtual_afe.py": "da3d3ca21e927abf136d6a0b0988c8d194b92b7c3e1d8748de55457c615cf744",
    "models/checkpoint_loader.py": "97bd5df477a6561ac342a62678ff73f79653cf0bfb602f80ab25897b714dc932",
    "models/identity.py": "b82a3f16f9744c2ecab0021689c5f2bf3d5d33d2cb58ac49f6022f90408dc1d8",
    "models/predict.py": "ad915c194d42badc943df410aed5774d9a102020b2bce22d516e429a853a8c55",
    "models/resnet18_architecture.py": "6270f48827f5f5444dc8b915eab7cdc27feb812cfd82832fcc3e231860d1e471",
    "models/runtime.py": "5d6de760d01bdea31c8e0f206038b2609b0505743c77ae8dbeea0b592fa349c4",
    "provenance.py": "b3e23da2fb5ab68b5a3bab05fde86ff391e0797fa62fbdffed1399284c3fc37d",
    "analysis/metrics.py": "afcb65c67d383644a8685ef9e4c7e14873e7bd56d4a3f9d86d4060d23414eba8",
    "config/study.yaml": "036d05ffe920cadd5763fdf1e1bcd88eaa5b2eedbb16978912ba4b7ca75f5caf",
    "config/reference.yaml": "64e2463f07d29d81df22e48269569b0590afa9822abc0a8bfc7c4c0f6aad7ad4",
}
ROWS_PER_SUBJECT = 65 * 52            # realizations x (cal + cal_rep + 50 queries)
PROTOCOL_PARAMS = ("lpf_hz", "hpf_hz", "snr_db", "fs_hz", "bits", "clip_rel")


class Refused(RuntimeError):
    pass


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_screen_module(p2screen_dir):
    p = os.path.join(p2screen_dir, "p2_screen_v1_1.py")
    src = open(p, "rb").read()
    if _sha_bytes(src) != EXPECTED_SCREEN_V11:
        raise SystemExit("REFUSED: p2screen/p2_screen_v1_1.py hash mismatch")
    loaded = sys.modules.get("p2_screen_v1_1")
    if loaded is not None and os.path.realpath(getattr(loaded, "__file__", "")) == os.path.realpath(p):
        return loaded
    mod = types.ModuleType("p2_screen_v1_1")
    mod.__file__ = p
    sys.modules["p2_screen_v1_1"] = mod
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------------------------------------ settings
def study_settings(V, pkg_root, protocol):
    """The frozen study.yaml with the single protocol override (seed_mode), cross-checked against the protocol."""
    import yaml
    st = yaml.safe_load(open(os.path.join(pkg_root, "config", "study.yaml")))
    study = copy.deepcopy(st)
    study["afe"]["seed_mode"] = protocol["hypotheses"]["noise_seed_mode"]
    if study["afe"]["seed_mode"] != "spec_literal":
        raise Refused("protocol noise_seed_mode is not spec_literal")
    ep = protocol["execution_plan"]["conditions"]
    for p in PROTOCOL_PARAMS:
        if [float(x) for x in study["grids"][p]] != [float(x) for x in ep["grids"][p]]:
            raise Refused(f"study.yaml grid {p} differs from the frozen execution plan")
    qd, cal = protocol["eligibility"]["query_design"], study["calibration"]
    checks = [(study["afe"]["noise_repetitions"], ep["noise_repetitions"]), (cal["segments_per_subject"], qd["calibration_windows"]),
              (cal["max_query_segments_per_subject"], qd["max_queries"]), (cal["query_selection"], qd["query_selection"]),
              (bool(cal["representative_calibration"]), qd["representative_calibration_windows"] == 1),
              (study["metrics"]["bootstrap_repetitions"], protocol["bootstrap"]["repetitions"]),
              (study["metrics"]["bootstrap_seed"], protocol["bootstrap"]["seed"]),
              (int((study.get("eligibility") or {}).get("min_eligible_segments_per_subject", 0)), 0)]
    for got, want in checks:
        if got != want:
            raise Refused(f"study setting {got!r} differs from the frozen protocol {want!r}")
    return study


def runner_files():
    return {n: _sha_file(os.path.join(HERE, n)) for n in ("p2_execute.py", "p2_analyze.py")}


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Exec:
    """Hash-pinned package modules used for execution, plus parameters, filter, conditions."""

    def __init__(self, V, code, pkg_root, protocol):
        import yaml
        self.components = {}
        for rel, exp in EXPECTED_EXEC_PKG.items():
            got = _sha_file(os.path.join(code.pkg_root, rel))
            if got != exp:
                raise Refused(f"package file {rel} differs from its pinned hash")
            self.components[f"pulsedb_afe/{rel}"] = got
        self.sweep = importlib.import_module("pulsedb_afe.experiments.sweep")
        self.design = importlib.import_module("pulsedb_afe.experiments.design")
        for m in (self.sweep, self.design):
            rel = os.path.relpath(os.path.realpath(m.__file__), code.pkg_root).replace(os.sep, "/")
            if _sha_file(m.__file__) != EXPECTED_EXEC_PKG.get(rel):
                raise Refused(f"loaded {rel} differs from its pinned hash")
        self.cfg = yaml.safe_load(open(os.path.join(code.pkg_root, "config", "reference.yaml")))
        self.study = study_settings(V, code.pkg_root, protocol)
        pp, cx = self.cfg["preprocessing"], self.cfg["context"]
        self.params = code.pipeline.PipelineParams(fs=pp["fs"], win=pp["segment_length"], flank=cx["segments_per_side"],
                                                   tol_factor=cx["timestamp_tol_factor"], min_left=cx["require_nl_ge"],
                                                   min_right=cx["require_nr_ge"], minmax_eps=pp["minmax_degenerate_threshold"])
        f = pp["filter"]
        self.sos = code.digital_filter.make_bandpass_sos(pp["fs"], f["order"], f["stopband_db"], f["band_hz"])
        self.conditions = self.design.build_conditions(self.study)
        ep = protocol["execution_plan"]["conditions"]
        n_real = sum(c.n_reps for c in self.conditions)
        if len(self.conditions) != ep["count"] or n_real * 52 != ROWS_PER_SUBJECT or \
                2 * n_real * 52 != protocol["execution_plan"]["forward_passes"]["per_subject"]:
            raise Refused("condition set differs from the frozen execution plan")
        cids = {c.cid for c in self.conditions}
        for t in ("SBP", "DBP"):
            for p in PROTOCOL_PARAMS:
                if f"{p}={float(protocol['hypotheses'][t][p]):g}" not in cids:
                    raise Refused(f"hypothesis level {t} {p} is not on the condition grid")


def load_predictors(code, ex, models_dir, device_name=None):
    """Real frozen models: hash BEFORE loading; identity gate of the package (enforced)."""
    import torch  # noqa: F401
    ck = importlib.import_module("pulsedb_afe.models.checkpoint_loader")
    pr = importlib.import_module("pulsedb_afe.models.predict")
    rt = importlib.import_module("pulsedb_afe.models.runtime")
    ident = importlib.import_module("pulsedb_afe.models.identity")
    r = ex.cfg["runtime"]
    rt.configure_runtime(r["seed"], r["num_cpu_threads"])
    device = rt.resolve_device(device_name or r["device"])
    fps = {t: ck.sha256(os.path.join(models_dir, f"pulsedb_ppgonly_resnet18_{t.lower()}.pt")) for t in ("SBP", "DBP")}
    for t in ("SBP", "DBP"):
        if fps[t] != EXPECTED[f"model_{t}"]:
            raise Refused(f"{t} checkpoint SHA-256 differs from the frozen model")
    identity = ident.verify_hashes(fps, ident.expected_hashes(ex.cfg), enforce=True)
    models = {t: ck.load_frozen(t, os.path.join(models_dir, f"pulsedb_ppgonly_resnet18_{t.lower()}.pt"), device) for t in ("SBP", "DBP")}
    batch = int(r["batch_size"])
    preds = {t: (lambda arr, m=models[t]: pr.predict(m, arr, batch, device)) for t in models}
    import torch as _t
    return preds, {"fingerprints": fps, "identity": identity, "device": str(device), "batch_size": batch,
                   "torch": _t.__version__, "num_threads": r["num_cpu_threads"], "runtime_seed": r["seed"]}


# ------------------------------------------------------------------------------------------------ per subject
def eligible_items(V, code, path, cohort_id, expected_n):
    """Re-derive the screening eligible windows (same package functions as P2-SCREEN v1.0/1.1) and attach the
    SegSBP/SegDBP labels of exactly those windows. Returns (mat_cm, items) with the file opened by the caller."""
    import numpy as np
    if V.probe_layout(path) != "REFS":
        raise Refused("recording layout is not the struct-array layout seen at screening")
    m0 = code.subject_mat.SubjectMat(path, max_cache=256)
    try:
        m = V.FieldGuard(m0)
        sids = {code.p2_case_label_check.decode(m.get(i, "SubjectID")) for i in range(m.n)}
        if len(sids) != 1 or {code.overlap.person_id(s) for s in sids} != {cohort_id}:
            raise Refused("SubjectID no longer matches the cohort identity")
        cids = [code.p2_case_label_check.decode(m.get(i, "CaseID")) for i in range(m.n)]
        if code.p2_rules.classify_case_identity(cids) != code.p2_rules.SINGLE_CASE:
            raise Refused("case identity no longer single")
        p, sos = V.params_and_filter(code)
        s = code.feas.scan_subject(m, p)
        base = s["context"] & s["chain_finite"]
        recon = np.zeros(m.n, bool)
        for k in np.flatnonzero(base):
            recon[k] = code.feas.recon_pass(m, int(k), p, sos) is True
        elig = np.flatnonzero(base & s["labels"] & recon)
        if len(elig) != expected_n:
            raise Refused(f"re-derived eligible windows {len(elig)} != screening count {expected_n}")
        items = [{"idx": int(k), "SBP_true": float(s["sbp"][k]), "DBP_true": float(s["dbp"][k])} for k in elig]
        return m0, m, items
    except Exception:
        m0.close()
        raise


def write_exclusive(path, text):
    """Create `path` with `text`; never replaces an existing file (tmp + hard link)."""
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return _sha_file(path)


def rows_to_csv(cols, rows):
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if (isinstance(v, float) and v != v) else (repr(float(v)) if isinstance(v, float) else v) for v in r])
    return buf.getvalue()


def run_subject(V, code, ex, predictors, path, cohort_id, expected_n):
    m0, m, items = eligible_items(V, code, path, cohort_id, expected_n)
    try:
        ref_rows = []
        rows, stats = ex.sweep.process_subject(m, cohort_id, [dict(x) for x in items], ex.conditions, predictors,
                                               ex.params, ex.sos, ex.study, ref_sink=ref_rows)
    finally:
        m0.close()
    if len(rows) != ROWS_PER_SUBJECT or any(k.startswith("subject_") for k in stats):
        raise Refused(f"process_subject returned {len(rows)} rows (expected {ROWS_PER_SUBJECT}), stats {dict(stats)}")
    return rows, ref_rows, dict(stats)


# ------------------------------------------------------------------------------------------------ cohort & chain
def load_cohort(V, cohort_dir, completion_record):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        if V.verify(cohort_dir) != 0:
            raise Refused("cohort record folder does not verify")
    sel_p = os.path.join(cohort_dir, "selected_cohort.txt")
    if V.sha_file(sel_p) != EXPECTED["selected_cohort_sha256"]:
        raise Refused("selected_cohort.txt differs from the signed cohort")
    if V.sha_file(completion_record) != EXPECTED["completion_record_sha256"]:
        raise Refused("signed completion record differs")
    ids = V.read_list(sel_p)
    with open(os.path.join(cohort_dir, "final_status.csv"), newline="") as f:
        st = {r["subject_id"]: r for r in csv.DictReader(f)}
    info = []
    for k, sid in enumerate(ids, 1):
        r = st.get(sid)
        if r is None or r["allocation_state"] != "SELECTED" or r["eligibility_state"] != "ELIGIBLE":
            raise Refused("cohort list and final status disagree")
        info.append({"k": k, "subject_id": sid, "file_sha256": r["file_sha256"], "n_eligible_windows": int(r["n_eligible_windows"]),
                     "screening_position": int(r["screening_position"])})
    return ids, info


def run_folders(out_root):
    """Run folders that hold or may hold results. A folder whose manifest shows that nothing was opened and nothing
    written (e.g. refused at preflight) is ignored; a folder without a manifest (crash) counts."""
    out = []
    for d in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, d)
        if not (d.startswith("p2_exec_run_") and os.path.isdir(p)):
            continue
        mp = os.path.join(p, "run_manifest.json")
        if os.path.isfile(mp):
            try:
                m = json.load(open(mp))
                if m.get("recordings_opened", 1) == 0 and m.get("subjects_this_run", 1) == 0:
                    continue
            except Exception:                                    # noqa: BLE001
                pass
        out.append(d)
    return out


def verify_run(V, d):
    """SHA256SUMS over the whole folder tree + audit-log hash chain + manifest line count."""
    if not verify_tree(d):
        return False
    al = os.path.join(d, "audit_log.jsonl")
    if os.path.isfile(al):
        ok, n = V.verify_audit_chain(al)
        m = json.load(open(os.path.join(d, "run_manifest.json")))
        return ok and m.get("audit_log", {}).get("lines") == n
    return True


def chain_state(V, out_root, last, settings_sha):
    """Verify a continuation chain ending at `last`; returns ({k: (folder, preds_sha, ref_sha)}, [folders oldest..last])."""
    chain, d = [], last
    while d:
        if not os.path.isdir(d):
            raise Refused(f"chain folder missing: {d}")
        if not verify_run(V, d):
            raise Refused(f"run folder {os.path.basename(d)} does not verify")
        m = json.load(open(os.path.join(d, "run_manifest.json")))
        if m.get("version") != VERSION or m.get("mode") != "run" or m.get("settings_sha256") != settings_sha:
            raise Refused(f"run folder {os.path.basename(d)} has other code or settings")
        chain.append((d, m))
        d = m.get("continue_from")
    chain.reverse()
    done = {}
    for d, m in chain:
        with open(os.path.join(d, "subject_progress.csv"), newline="") as f:
            for r in csv.DictReader(f):
                k = int(r["k"])
                if k in done:
                    raise Refused("a subject appears twice in the chain")
                for col in ("preds_sha256", "ref_sha256"):
                    fn = os.path.join(d, "subjects", f"{k:03d}_{'pred' if col == 'preds_sha256' else 'ref'}.csv")
                    if V.sha_file(fn) != r[col]:
                        raise Refused("per-subject file differs from its recorded hash")
                done[k] = (d, r["preds_sha256"], r["ref_sha256"])
    return done, [d for d, _ in chain]


# ------------------------------------------------------------------------------------------------ main flows
def settings_digest(ex, run_files, predictors_meta_static):
    blob = json.dumps({"study": ex.study, "conditions": [c.cid for c in ex.conditions], "params": ex.params.__dict__,
                       "pkg": ex.components, "runner": run_files, "models": predictors_meta_static}, sort_keys=True, default=str)
    return _sha_bytes(blob.encode())


def synthetic_check(V, code, ex, predictors):
    """One synthetic subject (invented waveform/labels) through eligibility re-derivation + process_subject + predictors."""
    sys.path.insert(0, os.path.dirname(V.__file__))
    import p2_screen_synth as Y
    with tempfile.TemporaryDirectory(prefix="p2exec_selfcheck_") as td:
        sid = "p900001"
        path = os.path.join(td, sid + ".mat")
        Y.write_subject_h5(path, Y.make_subject(sid, n_windows=60))
        t0 = time.time()
        rows, ref_rows, stats = run_subject(V, code, ex, predictors, path, sid, 58)
        dt_s = time.time() - t0
    import math
    n_nan = sum(1 for r in rows if not (isinstance(r[10], float) and math.isfinite(r[10])))
    return {"rows": len(rows), "nan_SBP_predictions": n_nan, "seconds": round(dt_s, 2), "stats": stats}


def main(argv=None, predictor_factory=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dry-run", "run"):
        s = sub.add_parser(name)
        for k in ("--protocol", "--freeze-sha256", "--freeze-record", "--allocation-dir", "--exp1-frozen", "--p2plan-dir", "--p2screen-dir",
                  "--pkg-root", "--recordings-dir", "--cohort-record", "--completion-record", "--models-dir", "--out-root"):
            s.add_argument(k, required=True)
        s.add_argument("--device", default=None, help="override reference.yaml runtime.device (auto|cpu|cuda); recorded")
        if name == "run":
            s.add_argument("--exec-note", required=True, help="signed execution-freeze note citing the SHA-256 of p2_execute.py and p2_analyze.py")
            s.add_argument("--max-subjects", type=int, default=0)
            s.add_argument("--continue-from", default="")
    v = sub.add_parser("verify")
    v.add_argument("--p2screen-dir", required=True)
    v.add_argument("--run-dir", required=True)
    s = sub.add_parser("assemble")
    for k in ("--p2screen-dir", "--last-run", "--cohort-record", "--completion-record", "--out-root"):
        s.add_argument(k, required=True)
    a = ap.parse_args(argv)
    V = load_screen_module(a.p2screen_dir)
    if a.cmd == "assemble":
        return assemble(V, a)
    if a.cmd == "verify":
        ok = verify_run(V, a.run_dir) if os.path.isdir(os.path.join(a.run_dir, "subjects")) else (V.verify(a.run_dir) == 0)
        print("VERIFIED" if ok else "VERIFICATION FAILED")
        return 0 if ok else 2
    return execute(V, a, predictor_factory)


def execute(V, a, predictor_factory=None):
    import yaml
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root) or V.is_within(out_root, a.recordings_dir):
        print("REFUSED: --out-root must exist and lie outside the recordings folder")
        return 2
    mode = "dryrun" if a.cmd == "dry-run" else "run"
    run_dir = os.path.join(out_root, f"p2_exec_{mode}_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(run_dir, exist_ok=False)
    os.makedirs(os.path.join(run_dir, "subjects"), exist_ok=False)
    manifest = {"version": VERSION, "mode": mode, "run_dir": run_dir, "started_utc": V.utc(), "args": vars(a), "recordings_opened": 0}
    checks, outcome, detail, log, gate = {}, "REFUSED_PREFLIGHT", "", None, None
    progress = []
    try:
        code = V.Code(a.p2plan_dir, a.pkg_root)
        a.batch = 1                                              # preflight() reads a.batch only for messages
        pf = V.preflight(a, code, checks)
        protocol = yaml.safe_load(open(a.protocol, encoding="utf-8"))
        ex = Exec(V, code, a.pkg_root, protocol)
        rf = runner_files()
        manifest.update(code_sha256=code.code_sha256, exec_components=ex.components, runner_files=rf,
                        study_effective=ex.study, n_conditions=len(ex.conditions))
        ids, info = load_cohort(V, a.cohort_record, a.completion_record)
        if len(ids) != protocol["planning"]["N_target"]:
            raise Refused("cohort size differs from N_target")
        checks["cohort"] = {"dir": os.path.realpath(a.cohort_record), "n": len(ids), "selected_cohort_sha256": EXPECTED["selected_cohort_sha256"],
                            "completion_record_sha256": EXPECTED["completion_record_sha256"]}
        if predictor_factory is None:
            predictors, pmeta = load_predictors(code, ex, a.models_dir, a.device)
        else:
            predictors, pmeta = predictor_factory(code, ex, a)
        manifest["models"] = pmeta
        settings_sha = settings_digest(ex, rf, {"fingerprints": pmeta.get("fingerprints"), "device": pmeta.get("device"),
                                               "torch": pmeta.get("torch")})
        manifest["settings_sha256"] = settings_sha
        log = V.AuditLog(os.path.join(run_dir, "audit_log.jsonl"), V.sha_file(a.protocol), code.code_sha256)
        log.write("EXEC_START", mode)
        checks["synthetic_subject"] = synthetic_check(V, code, ex, predictors)
        if checks["synthetic_subject"]["rows"] != ROWS_PER_SUBJECT:
            raise Refused("synthetic subject check failed")
        gate = code.p2_guard.RecordingGate(a.protocol, a.freeze_sha256, pf["reserve"], pf["pilots"], pf["order"], ids, a.recordings_dir)
        rd = os.path.realpath(a.recordings_dir)
        log.write("PREFLIGHT", "ok")
        outcome = "PREFLIGHT_OK"
        if mode == "dryrun":
            present = 0
            for it in info:
                p = gate.path_for(it["subject_id"])
                present += int(os.path.isfile(p) and not os.path.islink(p) and os.path.dirname(os.path.realpath(p)) == rd)
            sec = checks["synthetic_subject"]["seconds"]
            checks["estimate"] = {"seconds_per_subject_synthetic_58_windows": sec, "hours_for_cohort_approx": round(sec * len(ids) / 3600, 2),
                                  "note": "synthetic subject with 58 eligible windows; real subjects use the same 52 windows per realization"}
            outcome, detail = "DRY_RUN_OK", f"{present} of {len(ids)} cohort files present (stat only)"
        else:
            note = open(a.exec_note, encoding="utf-8").read()
            if not all(h in note for h in rf.values()):
                raise Refused("execution-freeze note does not cite the SHA-256 of p2_execute.py and p2_analyze.py")
            checks["exec_note"] = {"path": os.path.realpath(a.exec_note), "sha256": V.sha_file(a.exec_note)}
            existing = [os.path.join(out_root, d) for d in run_folders(out_root) if os.path.join(out_root, d) != run_dir]
            done, chain = ({}, [])
            if a.continue_from:
                done, chain = chain_state(V, out_root, os.path.realpath(a.continue_from), settings_sha)
            if set(map(os.path.realpath, existing)) != set(map(os.path.realpath, chain)):
                raise Refused("other run folders exist that are not part of the --continue-from chain")
            manifest["continue_from"] = os.path.realpath(a.continue_from) if a.continue_from else None
            manifest["chain"] = [os.path.basename(d) for d in chain]
            todo = [it for it in info if it["k"] not in done]
            if a.max_subjects:
                todo = todo[:a.max_subjects]
            prog_path = os.path.join(run_dir, "subject_progress.csv")
            with open(prog_path, "x", newline="") as pf_:
                csv.writer(pf_).writerow(["k", "subject_id", "n_rows", "preds_sha256", "ref_sha256", "seconds", "failed_windows"])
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
                rows, ref_rows, stats = run_subject(V, code, ex, predictors, path, sid, it["n_eligible_windows"])
                ps = write_exclusive(os.path.join(run_dir, "subjects", f"{k:03d}_pred.csv"), rows_to_csv(ex.sweep.COLS, rows))
                rs = write_exclusive(os.path.join(run_dir, "subjects", f"{k:03d}_ref.csv"),
                                     rows_to_csv(ex.sweep.REF_COLS, [[r[c] for c in ex.sweep.REF_COLS] for r in ref_rows]))
                nfail = sum(v for kk, v in stats.items() if kk.startswith("failed_window"))
                with open(prog_path, "a", newline="") as pf_:
                    csv.writer(pf_).writerow([k, sid, len(rows), ps, rs, round(time.time() - t0, 2), nfail])
                    pf_.flush(); os.fsync(pf_.fileno())
                progress.append(k)
                log.write("SUBJECT_DONE", f"{len(rows)} rows", None, k, sid, sid, fsha, [ps])
            n_done = len(done) + len(progress)
            outcome = "COMPLETE" if n_done == len(ids) else "PARTIAL"
            detail = f"{n_done} of {len(ids)} subjects done in the chain ({len(progress)} in this run)"
    except Exception as e:                                       # noqa: BLE001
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
    _finalize_tree(V, run_dir, manifest)
    print(json.dumps({"outcome": outcome, "exit_code": manifest["exit_code"], "detail": detail,
                      "recordings_opened": manifest["recordings_opened"], "subjects_this_run": len(progress),
                      **({"synthetic_subject": checks.get("synthetic_subject"), "estimate": checks.get("estimate"),
                          "device": (manifest.get("models") or {}).get("device")} if mode == "dryrun" else {})}, indent=2, default=str))
    print("Run folder:", run_dir)
    return manifest["exit_code"]


def _finalize_tree(V, d, manifest):
    """Like p2_screen finalize, but includes files in subfolders (subjects/)."""
    outs = {}
    for root, _, files in os.walk(d):
        for n in sorted(files):
            rel = os.path.relpath(os.path.join(root, n), d)
            if rel not in ("run_manifest.json", "SHA256SUMS.txt"):
                outs[rel] = V.sha_file(os.path.join(d, rel))
    manifest["outputs_sha256"] = outs
    with open(os.path.join(d, "run_manifest.json"), "x") as f:
        json.dump(manifest, f, indent=2, default=str)
    lines = []
    for root, _, files in os.walk(d):
        for n in sorted(files):
            rel = os.path.relpath(os.path.join(root, n), d)
            if rel != "SHA256SUMS.txt":
                lines.append(f"{V.sha_file(os.path.join(d, rel))}  {rel}")
    with open(os.path.join(d, "SHA256SUMS.txt"), "x", newline="\n") as f:
        f.write("\n".join(sorted(lines, key=lambda x: x.split("  ", 1)[1])) + "\n")


def verify_tree(d):
    """SHA256SUMS over a folder with subfolders; True if every file is listed and matches."""
    listed = {}
    for line in open(os.path.join(d, "SHA256SUMS.txt")):
        h, n = line.rstrip("\n").split("  ", 1)
        listed[n] = h
    actual = set()
    for root, _, files in os.walk(d):
        for n in files:
            rel = os.path.relpath(os.path.join(root, n), d)
            if rel != "SHA256SUMS.txt":
                actual.add(rel)
    if actual != set(listed):
        return False
    return all(_sha_file(os.path.join(d, n)) == h for n, h in listed.items())


def assemble(V, a):
    import contextlib, io
    out_root = os.path.realpath(a.out_root)
    try:
        last = os.path.realpath(a.last_run)
        m = json.load(open(os.path.join(last, "run_manifest.json")))
        if m.get("outcome") != "COMPLETE":
            raise Refused("the last run of the chain is not COMPLETE")
        ids, info = load_cohort(V, a.cohort_record, a.completion_record)
        done, chain = chain_state(V, out_root, last, m["settings_sha256"])
        existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root)]
        if set(existing) != set(map(os.path.realpath, chain)):
            raise Refused("run folders exist outside the chain")
        if sorted(done) != list(range(1, len(ids) + 1)):
            raise Refused("chain does not cover every cohort subject exactly once")
    except (Refused, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"REFUSED: {e}")
        return 2
    out = os.path.join(out_root, f"p2_exec_assembled_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "predictions.csv"), "x", newline="") as fp, open(os.path.join(out, "subject_reference.csv"), "x", newline="") as fr:
        for k in range(1, len(ids) + 1):
            d = done[k][0]
            for kind, fh in (("pred", fp), ("ref", fr)):
                with open(os.path.join(d, "subjects", f"{k:03d}_{kind}.csv"), newline="") as f:
                    lines = f.read().splitlines(keepends=True)
                fh.writelines(lines if k == 1 else lines[1:])
    man = {"version": VERSION, "mode": "assemble", "created_utc": V.utc(), "recordings_opened": 0, "chain": [os.path.basename(d) for d in chain],
           "last_run_manifest_sha256": V.sha_file(os.path.join(last, "run_manifest.json")), "settings_sha256": m["settings_sha256"],
           "n_subjects": len(ids), "selected_cohort_sha256": EXPECTED["selected_cohort_sha256"], "outcome": "ASSEMBLED", "exit_code": 0,
           "predictions_sha256": V.sha_file(os.path.join(out, "predictions.csv")), "runner_files": m["runner_files"],
           "study_effective": m["study_effective"], "models": m["models"]}
    V.finalize(out, man)
    print(json.dumps({"outcome": "ASSEMBLED", "n_subjects": len(ids), "chain": man["chain"], "predictions_sha256": man["predictions_sha256"]}, indent=2))
    print("Run folder:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
