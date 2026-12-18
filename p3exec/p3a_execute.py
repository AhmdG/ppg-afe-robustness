#!/usr/bin/env python3
"""P3A-EXEC-01 v1.0: Phase-3 Stage-3A (exploratory) runner: combined degradations on the 458 signed Phase-2 subjects.

Design (Specification v3.0 STAGE_3A, 30b73660..., loaded by hash; protocol section "Stage 3A: exploratory arms"):
  per target, the Phase-2 hypothesis levels = study grid at the spec's hypothesis index (0-based, mildest first),
  cross-checked against the frozen Phase-2 protocol hypotheses;
  singles  each parameter alone at its hypothesis level (as in the locked Phase-2 run)
  pairs    all 15 pairs of the six parameters at that target's hypothesis levels
  ladder   k = 1..6: every parameter at grid index min(k, its hypothesis index)
  Conditions shared by SBP and DBP are run once. First-order filters (D-7). The effective study is the Phase-2 one
  (P2-EXEC-01 study_settings: study.yaml + seed_mode spec_literal, noise seed base 20261014, 5 realisations), so the
  singles and clean reproduce the locked Phase-2 run.
Combined AFE: for a combination, the package's unchanged design.make_afe is called for each component single condition
  and the non-default fields of those AFEConfigs are merged into one AFEConfig (no field may be set twice); the package's
  unchanged VirtualAFE then applies them in its fixed stage order (LP -> HP -> noise -> sampling -> quantisation ->
  clipping). Singles and clean go to make_afe unchanged. Only the name make_afe inside the loaded sweep module is
  re-bound, for this process; no package file is changed.
Recording access: every cohort recording opened once, through the unchanged RecordingGate: protocol =
  p3_protocol_FROZEN.yaml (10fa1e49...), screening order = Phase-2 order, protected = the 580 Phase-3 positions + the
  5 pilots (P3-GATE-01 load_lists; reserve_ids.txt is not read), stage = the 458 signed Phase-2 subjects.
Reused unchanged, loaded by hash: p2exec/p2_execute.py (aabfaa29...), p2screen/p2_screen_v1_1.py (4bcff5ce...),
  p3exec/p3_gate.py (73f8067e...). Never overwrites; a new folder per invocation; console output holds counts only.

Subcommands
  dry-run   preflight + a synthetic subject through all conditions with the REAL models (rows, timing) + gate
            authorization of the 458 cohort paths (stat only). Opens NO recording.
  run       requires the signed F3A note citing the SHA-256 of p3a_execute.py and p3a_analyze.py. The first run must be
            a pilot (--max-subjects 1 or 2); every later run needs --continue-from and --repro (a PASS of the repro step).
  repro     clean and single conditions of a chain vs the locked Phase-2 predictions on the same windows (tolerance
            1e-6 mmHg, PI decision 30.11.2026). Opens NO recording.
  assemble  verifies a complete chain and writes predictions.csv + subject_reference.csv + design.json. Opens no recording.
  verify    SHA256SUMS + audit-log hash chain of a run folder.
Exit codes: 0 complete / ok; 3 partial; 2 refused, failed or unexpected (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import importlib.util
import io
import itertools
import json
import os
import re
import tempfile
import time
import traceback
import types

VERSION = "p3a_execute/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
PINS = {
    "p2_execute.py": "aabfaa29fc4d63a865a046c1a13e6ba390aaeede134b6ae320a42b3ea4013165",
    "p3_gate.py": "73f8067e39c23c10d3a636db5993aa6c6a15469b350229f5c5fe48ad1597892f",
    "afe_bp_specification_v3_0.py": "30b736608ef1e3c8361389ed873e657961626cf658d9306f4623f55c3eea17c6",
}
EXPECTED = {
    "p3_protocol_sha256": "10fa1e496968bfde5d7f908c26b7031f250299154c1e86dcaac73e0c7a773a32",
    "p2_assembled_manifest_sha256": "dfb7673cfe10779791734900ba4bde2ad11c0fb61e961cd2c4cebc76a57fd05d",
}
PARAMS = ("lpf_hz", "hpf_hz", "snr_db", "fs_hz", "bits", "clip_rel")
TARGETS = ("SBP", "DBP")
N_COHORT = 458
WINDOWS = 52
N_REALISATIONS = 143          # 1 clean + 18 single + 69 pair + 55 ladder realisations (derived and checked at run time)
REPRO_TOL = 1e-6              # mmHg, PI decision 30.11.2026 (as P2-SENS-01)
PILOT_MAX = 2
RUN_PREFIX = "p3a_run_"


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


def load_spec():
    p = os.path.join(HERE, "afe_bp_specification_v3_0.py")
    if sha_file(p) != PINS["afe_bp_specification_v3_0.py"]:
        raise Refused("afe_bp_specification_v3_0.py differs from its pinned SHA-256")
    s = importlib.util.spec_from_file_location("afe_bp_specification_v3_0_p3a", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def runner_files():
    return {n: sha_file(os.path.join(HERE, n)) for n in ("p3a_execute.py", "p3a_analyze.py")}


def mask(s):
    return re.sub(r"p\d{6}", "p######", str(s))


# ------------------------------------------------------------------------------------------------ design
def _cid(p, lv):
    return f"{p}={float(lv):g}"


def derive_design(S3A, grids, p2_hyp, reps):
    """Condition list of Stage 3A from the spec rule. Returns (singles, combos, readout, n_reps).
    singles: {cid: (param, level)}; combos: {cid: [single cids]}; readout[target] = {singles, pairs, ladder}."""
    if int(S3A["filter_order_in_combinations"]) != 1:
        raise Refused("Stage-3A filter order in combinations is not 1 (D-7)")
    singles, combos, readout = {}, {}, {}

    def single(p, idx):
        g = [float(x) for x in grids[p]]
        if not 0 <= idx < len(g):
            raise Refused(f"grid index {idx} outside the {p} grid")
        c = _cid(p, g[idx])
        singles.setdefault(c, (p, g[idx]))
        return c

    def combo(parts):
        parts = sorted(parts, key=lambda c: PARAMS.index(c.split("=")[0]))
        cid = "+".join(parts)
        combos.setdefault(cid, parts)
        return cid

    for t in TARGETS:
        hi = S3A["hypothesis_index"][t]
        hyp = {p: single(p, int(hi[p])) for p in PARAMS}
        for p in PARAMS:
            want = _cid(p, p2_hyp[t][p])
            if hyp[p] != want:
                raise Refused(f"{t} {p}: grid level at the spec's hypothesis index differs from the Phase-2 hypothesis level")
        pairs = [(hyp[a], hyp[b], combo([hyp[a], hyp[b]])) for a, b in itertools.combinations(PARAMS, 2)]
        ladder = [combo([single(p, min(k, int(hi[p]))) for p in PARAMS]) for k in range(1, 7)]
        if ladder[-1] != combo([hyp[p] for p in PARAMS]):
            raise Refused(f"{t}: ladder step 6 is not all six parameters at their hypothesis levels")
        readout[t] = {"singles": [hyp[p] for p in PARAMS], "pairs": pairs, "ladder": ladder}
    # only the hypothesis-level singles are run as single conditions; ladder components are used inside combos only
    run_singles = sorted({c for t in TARGETS for c in readout[t]["singles"]}, key=lambda c: (PARAMS.index(c.split("=")[0]), c))
    n_reps = {}
    for c in ["clean"] + run_singles:
        n_reps[c] = reps if c.startswith("snr_db=") else 1
    for c, parts in combos.items():
        n_reps[c] = reps if any(x.startswith("snr_db=") for x in parts) else 1
    return {c: singles[c] for c in run_singles}, {c: singles_of(parts, singles) for c, parts in combos.items()}, readout, n_reps


def singles_of(parts, singles):
    return [(c, singles[c][0], singles[c][1]) for c in parts]


class Exec3A:
    """Phase-2 effective study and package modules (P2-EXEC-01 Exec, unchanged), the Stage-3A conditions, combined AFE."""

    def __init__(self, E, V, code, pkg_root, p2_protocol):
        self.base = E.Exec(V, code, pkg_root, p2_protocol)          # pins package files, study = Phase-2 effective study
        self.sweep, self.design, self.study = self.base.sweep, self.base.design, self.base.study
        self.params, self.sos, self.cfg, self.components = self.base.params, self.base.sos, self.base.cfg, self.base.components
        a = self.study["afe"]
        if (a["seed_mode"], int(a["filter_order"]), a["noise_reference"]) != ("spec_literal", 1, "subject"):
            raise Refused("effective study is not the Phase-2 one (spec_literal, first order, subject noise reference)")
        S = load_spec()
        S3A = S.STAGE_3A
        if not str(S3A["noise_seed_base"]).startswith("as Phase 2 (20261014)") or int(a["random_seed_base"]) != 20261014:
            raise Refused("noise seed base differs from the spec's Stage-3A rule (as Phase 2, 20261014)")
        p2_hyp = {t: {p: float(p2_protocol["hypotheses"][t][p]) for p in PARAMS} for t in TARGETS}
        reps = int(a["noise_repetitions"])
        singles, combos, self.readout, self.n_reps = derive_design(S3A, self.study["grids"], p2_hyp, reps)
        D = self.design
        self.single_conds = {c: D.Condition(c, p, lv, self.n_reps[c]) for c, (p, lv) in singles.items()}
        self.combos = {c: [D.Condition(x, p, lv, 1) for x, p, lv in parts] for c, parts in combos.items()}
        self.conditions = [D.Condition("clean", "clean", None, 1)] + list(self.single_conds.values()) + \
                          [D.Condition(c, "combo", None, self.n_reps[c]) for c in self.combos]
        self.cids = [c.cid for c in self.conditions]
        n_real = sum(c.n_reps for c in self.conditions)
        if n_real != N_REALISATIONS or len(set(self.cids)) != len(self.cids):
            raise Refused(f"Stage-3A design has {n_real} realisations, expected {N_REALISATIONS}")
        self.rows_per_subject = n_real * WINDOWS
        self.design_record = {"singles": {c: [p, lv] for c, (p, lv) in singles.items()},
                              "combos": {c: [x for x, _, _ in parts] for c, parts in combos.items()},
                              "readout": self.readout, "n_reps": self.n_reps, "n_conditions": len(self.cids),
                              "n_realisations": n_real, "rows_per_subject": self.rows_per_subject,
                              "hypothesis_index": S3A["hypothesis_index"], "filter_order": 1}
        self.orig_make_afe = self.sweep.make_afe
        if self.orig_make_afe is not D.make_afe:
            raise Refused("sweep.make_afe is not the package's design.make_afe")
        self.AFEConfig = importlib.import_module("pulsedb_afe.afe.virtual_afe").AFEConfig
        self.VirtualAFE = importlib.import_module("pulsedb_afe.afe.virtual_afe").VirtualAFE
        self.sweep.make_afe = self.make_afe                         # re-bound for this process only

    def make_afe(self, cond, ref, fs, study, rep=0, segment_window=None):
        orig = self.orig_make_afe
        if cond.param != "combo":
            return orig(cond, ref, fs, study, rep, segment_window=segment_window)
        D = self.design
        base = dataclasses.asdict(orig(D.Condition("clean", "clean", None, 1), ref, fs, study, rep).config)
        merged, setby = dict(base), {}
        for comp in self.combos[cond.cid]:
            c = dataclasses.asdict(orig(comp, ref, fs, study, rep, segment_window=segment_window).config)
            for k, v in c.items():
                if v != base[k]:
                    if k in setby:
                        raise Refused(f"combination {cond.cid}: field {k} set by {setby[k]} and {comp.cid}")
                    merged[k], setby[k] = v, comp.cid
        return self.VirtualAFE(self.AFEConfig(**merged))


def run_subject(E, V, code, ex, predictors, path, cohort_id, expected_n):
    m0, m, items = E.eligible_items(V, code, path, cohort_id, expected_n)
    try:
        ref_rows = []
        rows, stats = ex.sweep.process_subject(m, cohort_id, [dict(x) for x in items], ex.conditions, predictors,
                                               ex.params, ex.sos, ex.study, ref_sink=ref_rows)
    finally:
        m0.close()
    if len(rows) != ex.rows_per_subject or any(k.startswith("subject_") for k in stats):
        raise Refused(f"process_subject returned {len(rows)} rows (expected {ex.rows_per_subject})")
    return rows, ref_rows, dict(stats)


# ------------------------------------------------------------------------------------------------ cohort, gate, chain
def load_cohort(E, V, cohort_dir, completion_record, p2order):
    ids, info = E.load_cohort(V, cohort_dir, completion_record)     # Phase-2 signed cohort (fbc45cac..., e01f1b45...)
    if len(ids) != N_COHORT:
        raise Refused(f"cohort has {len(ids)} subjects, expected {N_COHORT}")
    if not set(ids) <= set(p2order[:800]):
        raise Refused("cohort subjects outside Phase-2 screening positions 1-800")
    return ids, info


def build_gate(code, protocol_path, protocol_sha, L, ids, recordings_dir):
    """Unchanged RecordingGate: protected = the 580 Phase-3 positions; pilots; order = Phase-2 order; stage = cohort."""
    return code.p2_guard.RecordingGate(protocol_path, protocol_sha, L["p3"], L["pilots"], L["p2order"], list(ids), recordings_dir)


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
        if m.get("version") != VERSION or m.get("mode") != "run" or (settings_sha and m.get("settings_sha256") != settings_sha):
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
    blob = json.dumps({"study": ex.study, "design": ex.design_record, "params": ex.params.__dict__, "pkg": ex.components,
                       "runner": rf, "models": models_static}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def p2_locked(V, p2_assembled):
    d = os.path.realpath(p2_assembled)
    with contextlib.redirect_stdout(io.StringIO()):
        ok = V.verify(d) == 0
    if not ok or sha_file(os.path.join(d, "run_manifest.json")) != EXPECTED["p2_assembled_manifest_sha256"]:
        raise Refused("Phase-2 assembled folder does not verify or is not the locked main run")
    return d, json.load(open(os.path.join(d, "run_manifest.json")))


def synthetic_check(E, V, code, ex, predictors):
    sys.path.insert(0, os.path.dirname(V.__file__))
    import p2_screen_synth as Y
    with tempfile.TemporaryDirectory(prefix="p3a_selfcheck_") as td:
        sid = "p900001"
        path = os.path.join(td, sid + ".mat")
        Y.write_subject_h5(path, Y.make_subject(sid, n_windows=60))
        t0 = time.time()
        rows, _, stats = run_subject(E, V, code, ex, predictors, path, sid, 58)
        sec = time.time() - t0
    import math
    n_nan = sum(1 for r in rows if not (isinstance(r[10], float) and math.isfinite(r[10])))
    return {"rows": len(rows), "conditions": len({r[0] for r in rows}), "nan_SBP_predictions": n_nan,
            "failed_windows": sum(v for k, v in stats.items() if "failed_window" in k), "seconds": round(sec, 2)}


# ------------------------------------------------------------------------------------------------ main flows
def common(E, V, G, a, predictor_factory, checks):
    import yaml
    code = V.Code(a.p2plan_dir, a.pkg_root)
    if sha_file(a.p2_protocol) != V.EXPECTED["protocol_sha256"]:
        raise Refused("Phase-2 protocol differs from the frozen value")
    p2_protocol = yaml.safe_load(open(a.p2_protocol, encoding="utf-8"))
    psha = sha_file(a.protocol)
    if psha != EXPECTED["p3_protocol_sha256"]:
        raise Refused("p3_protocol_FROZEN.yaml differs from the frozen value")
    rd = os.path.realpath(a.recordings_dir)
    if os.path.basename(rd) != V.CANDIDATE_DIR_NAME:
        raise Refused(f"recordings dir must be {V.CANDIDATE_DIR_NAME}")
    L = G.load_lists(V, a.order, a.allocation_dir)
    checks["lists"] = L["counts"]
    ex = Exec3A(E, V, code, a.pkg_root, p2_protocol)
    ids, info = load_cohort(E, V, a.cohort_record, a.completion_record, L["p2order"])
    checks["cohort"] = {"n": len(ids), "selected_cohort_sha256": E.EXPECTED["selected_cohort_sha256"],
                        "completion_record_sha256": E.EXPECTED["completion_record_sha256"]}
    p2dir, p2man = p2_locked(V, a.p2_assembled)
    p2dev, p2torch = (p2man.get("models") or {}).get("device"), (p2man.get("models") or {}).get("torch")
    if predictor_factory is None:
        predictors, pmeta = E.load_predictors(code, ex, a.models_dir, a.device)
    else:
        predictors, pmeta = predictor_factory(code, ex, a)
    if pmeta.get("device") != p2dev:
        raise Refused(f"device {pmeta.get('device')} differs from the locked Phase-2 run's device {p2dev} (PI decision 30.11.2026)")
    checks["device"] = {"this_run": pmeta.get("device"), "phase2": p2dev, "torch_this_run": pmeta.get("torch"), "torch_phase2": p2torch,
                        "torch_same": pmeta.get("torch") == p2torch}
    rf = runner_files()
    settings_sha = settings_digest(ex, rf, {"fingerprints": pmeta.get("fingerprints"), "device": pmeta.get("device"),
                                            "torch": pmeta.get("torch")})
    gate = build_gate(code, a.protocol, psha, L, ids, a.recordings_dir)
    return code, psha, ex, ids, info, predictors, pmeta, rf, settings_sha, gate, rd


def execute(a, predictor_factory=None):
    E, V, G = load_modules(a.p2exec_dir, a.p2screen_dir)
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root) or V.is_within(out_root, a.recordings_dir):
        print("REFUSED: --out-root must exist and lie outside the recordings folder"); return 2
    mode = "dryrun" if a.cmd == "dry-run" else "run"
    run_dir = os.path.join(out_root, f"p3a_{mode}_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(os.path.join(run_dir, "subjects"), exist_ok=False)
    manifest = {"version": VERSION, "mode": mode, "run_dir": run_dir, "started_utc": V.utc(), "args": vars(a), "recordings_opened": 0}
    checks, outcome, detail, log, progress = {}, "REFUSED_PREFLIGHT", "", None, []
    try:
        code, psha, ex, ids, info, predictors, pmeta, rf, settings_sha, gate, rd = common(E, V, G, a, predictor_factory, checks)
        manifest.update(code_sha256=code.code_sha256, exec_components=ex.components, runner_files=rf,
                        pinned_modules={**PINS, "p2_screen_v1_1.py": E.EXPECTED_SCREEN_V11}, study_effective=ex.study,
                        design=ex.design_record, conditions=ex.cids, protocol_sha256=psha, models=pmeta, settings_sha256=settings_sha)
        log = V.AuditLog(os.path.join(run_dir, "audit_log.jsonl"), psha, code.code_sha256)
        log.write("P3A_START", mode)
        checks["synthetic_subject"] = synthetic_check(E, V, code, ex, predictors)
        if checks["synthetic_subject"]["rows"] != ex.rows_per_subject or checks["synthetic_subject"]["conditions"] != len(ex.cids):
            raise Refused("synthetic subject check failed")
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
            note = open(a.freeze_note, encoding="utf-8").read()
            if not all(h in note for h in rf.values()) or re.search(r"\[PI[:\]]", note):
                raise Refused("F3A note does not cite the SHA-256 of p3a_execute.py and p3a_analyze.py, or is not complete")
            checks["freeze_note"] = {"path": os.path.realpath(a.freeze_note), "sha256": sha_file(a.freeze_note)}
            existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root)
                        if os.path.join(out_root, d) != run_dir]
            done, chain = {}, []
            if a.continue_from:
                done, chain = chain_state(E, V, os.path.realpath(a.continue_from), settings_sha)
                rp = os.path.realpath(a.repro or "")
                rm = json.load(open(os.path.join(rp, "run_manifest.json"))) if a.repro else {}
                with contextlib.redirect_stdout(io.StringIO()):
                    rok = bool(a.repro) and V.verify(rp) == 0
                if not (rok and rm.get("outcome") == "REPRO_PASS" and rm.get("settings_sha256") == settings_sha
                        and set(rm.get("chain", [])) <= {os.path.basename(d) for d in chain}):
                    raise Refused("continuing needs --repro: a verified REPRO_PASS of this chain with the same settings")
                checks["repro"] = {"dir": rp, "manifest_sha256": sha_file(os.path.join(rp, "run_manifest.json"))}
            elif not 1 <= a.max_subjects <= PILOT_MAX:
                raise Refused(f"the first run must be a pilot: --max-subjects 1 to {PILOT_MAX}")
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
        log.write("P3A_END", outcome, reason_codes=[detail[:300]] if detail else [])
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
                      **({"synthetic_subject": syn, "estimate": checks.get("estimate"), "device": checks.get("device"),
                          "design": {k: (manifest.get("design") or {}).get(k) for k in ("n_conditions", "n_realisations", "rows_per_subject")}}
                         if mode == "dryrun" else {})}, indent=2, default=str))
    print("Run folder:", run_dir)
    return manifest["exit_code"]


def repro(a):
    """Clean + single conditions of a chain vs the locked Phase-2 predictions (same subject, condition, realisation,
    window, role). Opens no recording."""
    import numpy as np
    import pandas as pd
    E, V, G = load_modules(a.p2exec_dir, a.p2screen_dir)
    try:
        last = os.path.realpath(a.last_run)
        m = json.load(open(os.path.join(last, "run_manifest.json")))
        if m.get("version") != VERSION or m.get("outcome") not in ("PARTIAL", "COMPLETE"):
            raise Refused("--last-run is not a PARTIAL or COMPLETE p3a run")
        done, chain = chain_state(E, V, last, m["settings_sha256"])
        p2dir, _ = p2_locked(V, a.p2_assembled)
        keep = ["clean"] + list(m["design"]["singles"])
        mine = pd.concat([pd.read_csv(os.path.join(d, "subjects", f"{k:03d}_pred.csv")) for k, d in sorted(done.items())])
        mine = mine[mine.cid.isin(keep)]
        subjects = set(mine.subject)
        key = ["subject", "cid", "rep", "segment_index", "role"]
        ref = []
        for chunk in pd.read_csv(os.path.join(p2dir, "predictions.csv"), chunksize=500000):
            ref.append(chunk[chunk.subject.isin(subjects) & chunk.cid.isin(keep)])
        ref = pd.concat(ref)
        j = mine.merge(ref, on=key, how="outer", suffixes=("_3a", "_p2"), indicator=True)
        n_only = {k: int(v) for k, v in j["_merge"].value_counts().items()}
        both = j[j["_merge"] == "both"]
        dS = np.abs(both.SBP_hat_3a.to_numpy(float) - both.SBP_hat_p2.to_numpy(float))
        dD = np.abs(both.DBP_hat_3a.to_numpy(float) - both.DBP_hat_p2.to_numpy(float))
        nan_mismatch = int((np.isnan(both.SBP_hat_3a.to_numpy(float)) != np.isnan(both.SBP_hat_p2.to_numpy(float))).sum()
                           + (np.isnan(both.DBP_hat_3a.to_numpy(float)) != np.isnan(both.DBP_hat_p2.to_numpy(float))).sum())
        mx = lambda x: float(np.nanmax(x)) if len(x) and np.isfinite(x).any() else 0.0
        res = {"subjects": len(subjects), "conditions_compared": len(keep), "rows_3a": int(len(mine)), "rows_matched": int(len(both)),
               "rows_only_3a": n_only.get("left_only", 0), "rows_only_phase2": n_only.get("right_only", 0),
               "max_abs_diff_SBP": mx(dS), "max_abs_diff_DBP": mx(dD), "nan_pattern_mismatches": nan_mismatch, "tolerance_mmHg": REPRO_TOL}
        ok = (res["rows_matched"] == res["rows_3a"] > 0 and res["rows_only_3a"] == 0 and res["rows_only_phase2"] == 0
              and res["max_abs_diff_SBP"] <= REPRO_TOL and res["max_abs_diff_DBP"] <= REPRO_TOL and nan_mismatch == 0)
    except (Refused, OSError, KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"REFUSED: {mask(e)}"); return 2
    out = os.path.join(os.path.realpath(a.out_root), f"p3a_repro_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "repro.json"), "x") as f:
        json.dump(res, f, indent=2)
    man = {"version": VERSION, "mode": "repro", "created_utc": V.utc(), "recordings_opened": 0, "chain": [os.path.basename(d) for d in chain],
           "last_run_manifest_sha256": sha_file(os.path.join(last, "run_manifest.json")), "settings_sha256": m["settings_sha256"],
           "p2_assembled_manifest_sha256": EXPECTED["p2_assembled_manifest_sha256"], "outcome": "REPRO_PASS" if ok else "REPRO_FAIL",
           "exit_code": 0 if ok else 2, "result": res}
    V.finalize(out, man)
    print(json.dumps({"outcome": man["outcome"], **res}, indent=2))
    print("Run folder:", out)
    return man["exit_code"]


def assemble(a):
    E, V, G = load_modules(a.p2exec_dir, a.p2screen_dir)
    out_root = os.path.realpath(a.out_root)
    try:
        last = os.path.realpath(a.last_run)
        m = json.load(open(os.path.join(last, "run_manifest.json")))
        if m.get("outcome") != "COMPLETE" or m.get("version") != VERSION:
            raise Refused("the last run of the chain is not a COMPLETE p3a run")
        ids, info = E.load_cohort(V, a.cohort_record, a.completion_record)
        done, chain = chain_state(E, V, last, m["settings_sha256"])
        existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root)]
        if set(existing) != set(map(os.path.realpath, chain)):
            raise Refused("run folders exist outside the chain")
        if sorted(done) != list(range(1, len(ids) + 1)) or len(ids) != N_COHORT:
            raise Refused("chain does not cover every cohort subject exactly once")
    except (Refused, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"REFUSED: {mask(e)}"); return 2
    out = os.path.join(out_root, f"p3a_assembled_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "predictions.csv"), "x", newline="") as fp, open(os.path.join(out, "subject_reference.csv"), "x", newline="") as fr:
        for k in range(1, len(ids) + 1):
            for kind, fh in (("pred", fp), ("ref", fr)):
                with open(os.path.join(done[k], "subjects", f"{k:03d}_{kind}.csv"), newline="") as f:
                    lines = f.read().splitlines(keepends=True)
                fh.writelines(lines if k == 1 else lines[1:])
    with open(os.path.join(out, "design.json"), "x") as f:
        json.dump(m["design"], f, indent=2)
    man = {"version": VERSION, "mode": "assemble", "created_utc": V.utc(), "recordings_opened": 0, "chain": [os.path.basename(d) for d in chain],
           "last_run_manifest_sha256": sha_file(os.path.join(last, "run_manifest.json")), "settings_sha256": m["settings_sha256"],
           "n_subjects": len(ids), "selected_cohort_sha256": E.EXPECTED["selected_cohort_sha256"], "outcome": "ASSEMBLED", "exit_code": 0,
           "predictions_sha256": sha_file(os.path.join(out, "predictions.csv")), "runner_files": m["runner_files"],
           "study_effective": m["study_effective"], "design": m["design"], "conditions": m["conditions"], "models": m["models"]}
    V.finalize(out, man)
    print(json.dumps({"outcome": "ASSEMBLED", "n_subjects": len(ids), "chain": man["chain"], "predictions_sha256": man["predictions_sha256"]}, indent=2))
    print("Run folder:", out)
    return 0


def main(argv=None, predictor_factory=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dry-run", "run"):
        s = sub.add_parser(name)
        for k in ("--protocol", "--p2-protocol", "--order", "--allocation-dir", "--cohort-record", "--completion-record", "--p2-assembled",
                  "--p2exec-dir", "--p2plan-dir", "--p2screen-dir", "--pkg-root", "--recordings-dir", "--models-dir", "--out-root"):
            s.add_argument(k, required=True)
        s.add_argument("--device", default=None)
        if name == "run":
            s.add_argument("--freeze-note", required=True)
            s.add_argument("--max-subjects", type=int, default=0)
            s.add_argument("--continue-from", default="")
            s.add_argument("--repro", default="")
    r = sub.add_parser("repro")
    for k in ("--p2exec-dir", "--p2screen-dir", "--last-run", "--p2-assembled", "--out-root"):
        r.add_argument(k, required=True)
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
    if a.cmd == "repro":
        return repro(a)
    if a.cmd == "assemble":
        return assemble(a)
    return execute(a, predictor_factory)


if __name__ == "__main__":
    raise SystemExit(main())
