#!/usr/bin/env python3
"""P2-SENS-01 (v1.0): Specification v2.0 sensitivity analyses S1-S5 on the signed 458-subject Phase-2 cohort.

Secondary robustness analyses (pre-specified in Specification v2.0 SENSITIVITY_ANALYSES; NOT part of the frozen
Phase-2 protocol; they cannot change the 12 confirmatory results). S6 is omitted: every cohort subject has >= 52
eligible windows, so S6 (drop subjects with < 10) is the identity.

Each Sk = the Phase-2 effective study (study.yaml + seed_mode spec_literal) with exactly the package registry's
overrides (experiments/sensitivity.build_sensitivity_study), run on the conditions the change can affect (clean always
runs), with the package's unchanged process_subject, models and AFE. Every subject's recording is opened ONCE per run
(through RecordingGate, stage = the signed cohort) and all requested Sk are computed from it.

Subcommands
  dry-run   preflight (as P2-EXEC-01) + per-Sk settings check + a synthetic subject through all Sk with the REAL models
            (timing estimate) + gate stat of the cohort paths. Opens NO recording.
  run       requires the signed sensitivity-freeze note citing this file's SHA-256. --max-subjects N, --continue-from DIR.
  compare   frozen comparison against the LOCKED main run (assembled dfb7673c..., analysis c95eda85...): package metrics
            (B = 2000, seed 20261014) per Sk, analysis.sensitivity_compare (spec verdict: immaterial iff every
            calibration-free headline tolerated level at 1 mmHg moves <= 1 grid step), paired delta differences, query
            overlap (S3), and a clean-reproducibility check (clean predictions must equal the main run's on the same
            windows). Opens NO recording.
Exit codes: 0 complete / ok; 3 partial; 2 refused or unexpected (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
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

VERSION = "p2_sensitivity/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
SIDS_ALL = ("S1", "S2", "S3", "S4", "S5")
EXPECTED_EXECUTE = "aabfaa29fc4d63a865a046c1a13e6ba390aaeede134b6ae320a42b3ea4013165"
EXPECTED = {
    "assembled_manifest_sha256": "dfb7673cfe10779791734900ba4bde2ad11c0fb61e961cd2c4cebc76a57fd05d",
    "analysis_manifest_sha256": "c95eda852190ed3731b0d401ee1a45c3edf9548dc2d7fa350a1892a187f1b12f",
}
PKG_PINS = {
    "experiments/sensitivity.py": "edebc630205aa4d7824ba4f53d63af42950dcb2c055760fc9462e95fdf7850e2",
    "analysis/sensitivity_compare.py": "b5efec7d24a067c12514d3ebb5bd64192dbdeeb35112dbdb3c2ab319cd57e26e",
    "spec/afe_bp_specification_v2_0.py": "367e509725f84e3136f2cb9b44e9a7b71c29716205284f747cc2d4d0dee3eac8",
}
DECLARED = {"S1": {"afe.noise_reference"}, "S2": {"afe.ref_range_pct", "afe.ref_peak_pct"}, "S3": {"calibration.query_selection"},
            "S4": {"afe.filter_order"}, "S5": {"afe.random_seed_base", "afe.noise_repetitions"}}
EXPECTED_ROWS = {"S1": 36 * 52, "S2": 12 * 52, "S3": 65 * 52, "S4": 14 * 52, "S5": 71 * 52}


class Refused(RuntimeError):
    pass


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_execute():
    p = os.path.join(HERE, "p2_execute.py")
    src = open(p, "rb").read()
    if hashlib.sha256(src).hexdigest() != EXPECTED_EXECUTE:
        raise SystemExit("REFUSED: p2_execute.py hash mismatch")
    loaded = sys.modules.get("p2_execute")
    if loaded is not None and os.path.realpath(getattr(loaded, "__file__", "")) == os.path.realpath(p):
        return loaded
    mod = types.ModuleType("p2_execute")
    mod.__file__ = p
    sys.modules["p2_execute"] = mod
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


def pkg_modules(code):
    for rel, h in PKG_PINS.items():
        if _sha(os.path.join(code.pkg_root, rel)) != h:
            raise Refused(f"package file {rel} differs from its pinned hash")
    S = importlib.import_module("pulsedb_afe.experiments.sensitivity")
    SC = importlib.import_module("pulsedb_afe.analysis.sensitivity_compare")
    prov = importlib.import_module("pulsedb_afe.provenance")
    for m in (S, SC):
        if not os.path.realpath(m.__file__).startswith(code.pkg_root + os.sep):
            raise Refused(f"{m.__name__} not loaded from --pkg-root")
    return S, SC, prov


def sens_setup(ex, S, prov, sids):
    """Per Sk: study, conditions, expected rows; the change must be exactly the registry's declared keys."""
    out = {}
    for sid in sids:
        st = S.build_sensitivity_study(ex.study, sid)
        actual = set(prov.diff_settings(ex.study, st))
        if actual != DECLARED[sid] or set(S.declared_diff(ex.study, sid)) != DECLARED[sid]:
            raise Refused(f"{sid}: settings change {sorted(actual)} differs from the declared {sorted(DECLARED[sid])}")
        aff = S.SENSITIVITIES[sid][3]
        only = None if set(aff) == set(S.ALL_PARAMS) else tuple(aff)
        conds = ex.design.build_conditions(st, only)
        n_rows = sum(c.n_reps for c in conds) * 52
        if n_rows != EXPECTED_ROWS[sid]:
            raise Refused(f"{sid}: {n_rows} rows per subject, expected {EXPECTED_ROWS[sid]}")
        out[sid] = {"study": st, "conditions": conds, "rows": n_rows, "only": list(only) if only else None}
    return out


def run_subject_all(E, V, code, ex, setup, predictors, path, cohort_id, expected_n):
    m0, m, items = E.eligible_items(V, code, path, cohort_id, expected_n)
    res = {}
    try:
        for sid, s in setup.items():
            rows, stats = ex.sweep.process_subject(m, cohort_id, [dict(x) for x in items], s["conditions"], predictors,
                                                   ex.params, ex.sos, s["study"], ref_sink=None)
            if len(rows) != s["rows"] or any(k.startswith("subject_") for k in stats):
                raise Refused(f"{sid}: process_subject returned {len(rows)} rows (expected {s['rows']}), stats {dict(stats)}")
            res[sid] = (rows, dict(stats))
    finally:
        m0.close()
    return res


def synthetic_check(E, V, code, ex, setup, predictors):
    sys.path.insert(0, os.path.dirname(V.__file__))
    import p2_screen_synth as Y
    with tempfile.TemporaryDirectory(prefix="p2sens_selfcheck_") as td:
        sid = "p900001"
        path = os.path.join(td, sid + ".mat")
        Y.write_subject_h5(path, Y.make_subject(sid, n_windows=60))
        t0 = time.time()
        res = run_subject_all(E, V, code, ex, setup, predictors, path, sid, 58)
        sec = time.time() - t0
    return {"rows": {k: len(v[0]) for k, v in res.items()}, "seconds": round(sec, 2)}


def run_folders(out_root):
    out = []
    for d in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, d)
        if not (d.startswith("p2_sens_run_") and os.path.isdir(p)):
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


def chain_state(E, V, last, settings_sha, sids):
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
                shas = json.loads(r["sha256_by_sid"])
                for sid in sids:
                    if V.sha_file(os.path.join(d, "subjects", f"{k:03d}_{sid}.csv")) != shas[sid]:
                        raise Refused("per-subject file differs from its recorded hash")
                done[k] = d
    return done, [d for d, _ in chain]


def common_setup(E, V, a, predictor_factory, checks):
    import yaml
    code = V.Code(a.p2plan_dir, a.pkg_root)
    a.batch = 1
    pf = V.preflight(a, code, checks)
    protocol = yaml.safe_load(open(a.protocol, encoding="utf-8"))
    ex = E.Exec(V, code, a.pkg_root, protocol)
    S, SC, prov = pkg_modules(code)
    sids = tuple(x for x in a.sens.split(",") if x)
    if not sids or any(s not in SIDS_ALL for s in sids) or len(set(sids)) != len(sids):
        raise Refused(f"--sens must list some of {SIDS_ALL}")
    setup = sens_setup(ex, S, prov, sids)
    ids, info = E.load_cohort(V, a.cohort_record, a.completion_record)
    if len(ids) != protocol["planning"]["N_target"]:
        raise Refused("cohort size differs from N_target")
    if predictor_factory is None:
        predictors, pmeta = E.load_predictors(code, ex, a.models_dir, a.device)
    else:
        predictors, pmeta = predictor_factory(code, ex, a)
    rf = {n: _sha(os.path.join(HERE, n)) for n in ("p2_sensitivity.py", "p2_execute.py")}
    blob = json.dumps({"sids": list(sids), "studies": {k: v["study"] for k, v in setup.items()},
                       "conditions": {k: [c.cid for c in v["conditions"]] for k, v in setup.items()}, "pkg": ex.components,
                       "pins": PKG_PINS, "runner": rf, "models": {"fingerprints": pmeta.get("fingerprints"), "device": pmeta.get("device"),
                                                                 "torch": pmeta.get("torch")}}, sort_keys=True, default=str)
    settings_sha = hashlib.sha256(blob.encode()).hexdigest()
    return code, pf, protocol, ex, S, SC, prov, sids, setup, ids, info, predictors, pmeta, rf, settings_sha


def execute(E, V, a, predictor_factory=None):
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root) or V.is_within(out_root, a.recordings_dir):
        print("REFUSED: --out-root must exist and lie outside the recordings folder")
        return 2
    mode = "dryrun" if a.cmd == "dry-run" else "run"
    run_dir = os.path.join(out_root, f"p2_sens_{mode}_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(os.path.join(run_dir, "subjects"), exist_ok=False)
    manifest = {"version": VERSION, "mode": mode, "run_dir": run_dir, "started_utc": V.utc(), "args": vars(a), "recordings_opened": 0}
    checks, outcome, detail, log, progress = {}, "REFUSED_PREFLIGHT", "", None, []
    try:
        (code, pf, protocol, ex, S, SC, prov, sids, setup, ids, info, predictors, pmeta, rf, settings_sha) = \
            common_setup(E, V, a, predictor_factory, checks)
        manifest.update(code_sha256=code.code_sha256, runner_files=rf, sids=list(sids), models=pmeta, settings_sha256=settings_sha,
                        sens_settings={k: {"only": v["only"], "rows_per_subject": v["rows"], "n_conditions": len(v["conditions"]),
                                           "study": v["study"]} for k, v in setup.items()})
        log = V.AuditLog(os.path.join(run_dir, "audit_log.jsonl"), V.sha_file(a.protocol), code.code_sha256)
        log.write("SENS_START", mode)
        checks["synthetic_subject"] = synthetic_check(E, V, code, ex, setup, predictors)
        gate = code.p2_guard.RecordingGate(a.protocol, a.freeze_sha256, pf["reserve"], pf["pilots"], pf["order"], ids, a.recordings_dir)
        rd = os.path.realpath(a.recordings_dir)
        log.write("PREFLIGHT", "ok")
        outcome = "PREFLIGHT_OK"
        if mode == "dryrun":
            present = sum(int(os.path.isfile(p) and not os.path.islink(p) and os.path.dirname(os.path.realpath(p)) == rd)
                          for p in (gate.path_for(it["subject_id"]) for it in info))
            sec = checks["synthetic_subject"]["seconds"]
            checks["estimate"] = {"seconds_per_subject_synthetic": sec, "hours_for_cohort_approx": round(sec * len(ids) / 3600, 2)}
            outcome, detail = "DRY_RUN_OK", f"{present} of {len(ids)} cohort files present (stat only)"
        else:
            note = open(a.freeze_note, encoding="utf-8").read()
            if rf["p2_sensitivity.py"] not in note:
                raise Refused("sensitivity-freeze note does not cite the SHA-256 of p2_sensitivity.py")
            checks["freeze_note"] = {"path": os.path.realpath(a.freeze_note), "sha256": V.sha_file(a.freeze_note)}
            existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root) if os.path.join(out_root, d) != run_dir]
            done, chain = ({}, [])
            if a.continue_from:
                done, chain = chain_state(E, V, os.path.realpath(a.continue_from), settings_sha, sids)
            if set(existing) != set(map(os.path.realpath, chain)):
                raise Refused("other sensitivity run folders exist that are not part of the --continue-from chain")
            manifest["continue_from"] = os.path.realpath(a.continue_from) if a.continue_from else None
            manifest["chain"] = [os.path.basename(d) for d in chain]
            todo = [it for it in info if it["k"] not in done]
            if a.max_subjects:
                todo = todo[:a.max_subjects]
            prog = os.path.join(run_dir, "subject_progress.csv")
            with open(prog, "x", newline="") as f:
                csv.writer(f).writerow(["k", "subject_id", "sha256_by_sid", "seconds"])
            for it in todo:
                sid_c, k = it["subject_id"], it["k"]
                path = gate.path_for(sid_c)
                if os.path.islink(path) or os.path.dirname(os.path.realpath(path)) != rd:
                    raise Refused(f"cohort #{k}: recording path is a link or outside the candidate folder")
                fsha = V.sha_file(path)
                manifest["recordings_opened"] += 1
                if fsha != it["file_sha256"]:
                    raise Refused(f"cohort #{k}: recording hash differs from screening")
                t0 = time.time()
                res = run_subject_all(E, V, code, ex, setup, predictors, path, sid_c, it["n_eligible_windows"])
                shas = {sid: E.write_exclusive(os.path.join(run_dir, "subjects", f"{k:03d}_{sid}.csv"), E.rows_to_csv(ex.sweep.COLS, res[sid][0]))
                        for sid in sids}
                with open(prog, "a", newline="") as f:
                    csv.writer(f).writerow([k, sid_c, json.dumps(shas, sort_keys=True), round(time.time() - t0, 2)])
                    f.flush(); os.fsync(f.fileno())
                progress.append(k)
                log.write("SUBJECT_DONE", ",".join(sids), None, k, sid_c, sid_c, fsha)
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
        log.write("SENS_END", outcome, reason_codes=[detail[:300]] if detail else [])
        manifest["audit_log"] = {"lines": log.n, "last_line_sha256": log.prev}
        log.close()
    for leftover in os.listdir(os.path.join(run_dir, "subjects")):
        if leftover.startswith(".tmp_"):
            os.unlink(os.path.join(run_dir, "subjects", leftover))
    manifest.update(finished_utc=V.utc(), outcome=outcome, detail=detail, checks=checks, subjects_this_run=len(progress),
                    exit_code={"COMPLETE": 0, "DRY_RUN_OK": 0, "PARTIAL": 3}.get(outcome, 2))
    E._finalize_tree(V, run_dir, manifest)
    print(json.dumps({"outcome": outcome, "exit_code": manifest["exit_code"], "detail": re.sub(r"p\d{6}", "p######", detail),
                      "recordings_opened": manifest["recordings_opened"], "subjects_this_run": len(progress),
                      **({"synthetic_subject": checks.get("synthetic_subject"), "estimate": checks.get("estimate"),
                          "device": (manifest.get("models") or {}).get("device")} if mode == "dryrun" else {})}, indent=2, default=str))
    print("Run folder:", run_dir)
    return manifest["exit_code"]


# ------------------------------------------------------------------------------------------------ compare (frozen)
def compare(E, V, a):
    import contextlib, io
    import pandas as pd
    import yaml
    out_root = os.path.realpath(a.out_root)
    try:
        code = V.Code(a.p2plan_dir, a.pkg_root)
        protocol = yaml.safe_load(open(a.protocol, encoding="utf-8"))
        if V.sha_file(a.protocol) != V.EXPECTED["protocol_sha256"]:
            raise Refused("protocol hash differs")
        ex = E.Exec(V, code, a.pkg_root, protocol)
        S, SC, prov = pkg_modules(code)
        M = importlib.import_module("pulsedb_afe.analysis.metrics")
        last = os.path.realpath(a.last_run)
        lm = json.load(open(os.path.join(last, "run_manifest.json")))
        if lm.get("outcome") != "COMPLETE" or lm.get("version") != VERSION:
            raise Refused("the last sensitivity run is not COMPLETE")
        sids = tuple(lm["sids"])
        setup = sens_setup(ex, S, prov, sids)
        ids, info = E.load_cohort(V, a.cohort_record, a.completion_record)
        done, chain = chain_state(E, V, last, lm["settings_sha256"], sids)
        existing = [os.path.realpath(os.path.join(out_root, d)) for d in run_folders(out_root)]
        if set(existing) != set(map(os.path.realpath, chain)) or sorted(done) != list(range(1, len(ids) + 1)):
            raise Refused("the chain does not cover every cohort subject exactly once, or other run folders exist")
        asm, an = os.path.realpath(a.assembled), os.path.realpath(a.analysis)
        for d, key in ((asm, "assembled_manifest_sha256"), (an, "analysis_manifest_sha256")):
            with contextlib.redirect_stdout(io.StringIO()):
                ok = V.verify(d) == 0
            if not ok or V.sha_file(os.path.join(d, "run_manifest.json")) != EXPECTED[key]:
                raise Refused(f"{os.path.basename(d)} does not verify or is not the locked main result")
        exec_models = json.load(open(os.path.join(asm, "run_manifest.json")))["models"]["fingerprints"]
        if exec_models != lm["models"]["fingerprints"]:
            raise Refused("sensitivity runs used other checkpoints than the main run")
    except (Refused, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"REFUSED: {e}")
        return 2
    B, seed = int(protocol["bootstrap"]["repetitions"]), int(protocol["bootstrap"]["seed"])
    out = os.path.join(out_root, f"p2_sens_compare_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{V.secrets.token_hex(4)}")
    os.makedirs(os.path.join(out, "main"), exist_ok=False)
    fps = lm["models"]["fingerprints"]
    # main run tables in the layout analysis.sensitivity_compare.Run expects
    for src, dst in (("per_subject_metrics.csv", "per_subject_metrics.csv"), ("summary_macro.csv", "summary_macro.csv"),
                     ("tolerance_table_descriptive.csv", "tolerance_table.csv")):
        with open(os.path.join(an, src), "rb") as fi, open(os.path.join(out, "main", dst), "xb") as fo:
            fo.write(fi.read())
    with open(os.path.join(out, "main", "run_meta.json"), "x") as f:
        json.dump({"study": ex.study, "fingerprints": fps}, f, indent=2, default=str)
    main_run = SC.Run(os.path.join(out, "main"))
    main_pred = pd.read_csv(os.path.join(asm, "predictions.csv"))
    mclean = main_pred[main_pred.cid == "clean"][["subject", "segment_index", "SBP_hat", "DBP_hat"]].drop_duplicates(["subject", "segment_index"])
    summary = {"main_run": {"assembled": asm, "analysis": an}, "main_vs_spec_phase1": SC.phase1_check(main_run), "sensitivities": []}
    shifts_all, diffs_all, ov_all, repro = [], [], [], {}
    for sid in sids:
        parts = [pd.read_csv(os.path.join(done[k], "subjects", f"{k:03d}_{sid}.csv")) for k in range(1, len(ids) + 1)]
        pred = pd.concat(parts, ignore_index=True)
        sd = os.path.join(out, sid)
        os.makedirs(sd)
        ev = M.eval_table(pred)
        ps = M.per_subject(ev)
        macro = M.macro_table(ps, M.cond_meta(pred), B, seed)
        tol = M.tolerance_table(macro, (0.5, 1.0, 2.0))
        for name, df in (("per_subject_metrics.csv", ps), ("summary_macro.csv", macro), ("tolerance_table.csv", tol)):
            with open(os.path.join(sd, name), "x", newline="") as f:
                df.to_csv(f, index=False)
        with open(os.path.join(sd, "run_meta.json"), "x") as f:
            json.dump({"study": setup[sid]["study"], "fingerprints": fps}, f, indent=2, default=str)
        sens = SC.Run(sd)
        res, shifts = SC.compare_one(sid, main_run, sens, B)
        summary["sensitivities"].append(res)
        shifts_all.append(shifts.assign(sid=sid))
        diffs_all.append(SC.paired_delta_diff(main_run, sens, B, seed).assign(sid=sid))
        sc = pred[pred.cid == "clean"][["subject", "segment_index", "SBP_hat", "DBP_hat"]].drop_duplicates(["subject", "segment_index"])
        j = sc.merge(mclean, on=["subject", "segment_index"], suffixes=("_s", "_m"))
        repro[sid] = {"common_clean_windows": int(len(j)),
                      "max_abs_diff_SBP": float((j.SBP_hat_s - j.SBP_hat_m).abs().max()) if len(j) else None,
                      "max_abs_diff_DBP": float((j.DBP_hat_s - j.DBP_hat_m).abs().max()) if len(j) else None}
        if sid == "S3":
            with tempfile.TemporaryDirectory() as td:
                pm, psn = os.path.join(td, "m.csv"), os.path.join(td, "s.csv")
                main_pred[["subject", "cid", "rep", "role", "segment_index"]].to_csv(pm, index=False)
                pred[["subject", "cid", "rep", "role", "segment_index"]].to_csv(psn, index=False)
                ov = SC.query_overlap(pm, psn).assign(sid=sid)
            ov_all.append(ov)
            res["query_overlap_mean_jaccard"] = float(ov.jaccard.mean()) if len(ov) else None
    tol_repro = 1e-6
    repro["all_equal_within"] = tol_repro
    repro["ok"] = all(v["common_clean_windows"] > 0 and v["max_abs_diff_SBP"] <= tol_repro and v["max_abs_diff_DBP"] <= tol_repro
                      for k, v in repro.items() if k in sids)
    pd.concat(shifts_all).to_csv(os.path.join(out, "tolerance_shift_long.csv"), index=False)
    pd.concat(diffs_all).to_csv(os.path.join(out, "paired_delta_diff.csv"), index=False)
    if ov_all:
        pd.concat(ov_all).to_csv(os.path.join(out, "query_overlap.csv"), index=False)
    with open(os.path.join(out, "clean_reproducibility.json"), "x") as f:
        json.dump(repro, f, indent=2)
    with open(os.path.join(out, "sensitivity_summary.json"), "x") as f:
        json.dump(summary, f, indent=2, default=str)
    md = SC.to_markdown(summary)
    md += f"\nClean-reproducibility check (clean predictions vs the locked main run, same windows): {'PASS' if repro['ok'] else 'FAIL'}\n"
    with open(os.path.join(out, "sensitivity_report.md"), "x") as f:
        f.write(md)
    m = {"version": VERSION, "mode": "compare", "created_utc": V.utc(), "recordings_opened": 0, "chain": [os.path.basename(d) for d in chain],
         "last_run_manifest_sha256": V.sha_file(os.path.join(last, "run_manifest.json")), "settings_sha256": lm["settings_sha256"],
         "main_assembled_manifest_sha256": EXPECTED["assembled_manifest_sha256"], "main_analysis_manifest_sha256": EXPECTED["analysis_manifest_sha256"],
         "B": B, "seed": seed, "clean_reproducibility_ok": repro["ok"], "tool_sha256": _sha(os.path.abspath(__file__)),
         "verdicts": {r["sid"]: r["headline"]["verdict"] for r in summary["sensitivities"]},
         "outcome": "COMPARED", "exit_code": 0 if repro["ok"] else 2}
    E._finalize_tree(V, out, m)
    print(re.sub(r"p\d{6}", "p######", md))
    print("Run folder:", out)
    return m["exit_code"]


def main(argv=None, predictor_factory=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = ("--protocol", "--freeze-sha256", "--freeze-record", "--allocation-dir", "--exp1-frozen", "--p2plan-dir", "--p2screen-dir",
              "--pkg-root", "--recordings-dir", "--cohort-record", "--completion-record", "--models-dir", "--out-root")
    for name in ("dry-run", "run"):
        s = sub.add_parser(name)
        for k in common:
            s.add_argument(k, required=True)
        s.add_argument("--sens", default=",".join(SIDS_ALL))
        s.add_argument("--device", default=None)
        if name == "run":
            s.add_argument("--freeze-note", required=True)
            s.add_argument("--max-subjects", type=int, default=0)
            s.add_argument("--continue-from", default="")
    c = sub.add_parser("compare")
    for k in ("--protocol", "--p2plan-dir", "--p2screen-dir", "--pkg-root", "--cohort-record", "--completion-record", "--last-run",
              "--assembled", "--analysis", "--out-root"):
        c.add_argument(k, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--p2screen-dir", required=True)
    v.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    E = load_execute()
    V = E.load_screen_module(a.p2screen_dir)
    if a.cmd == "verify":
        ok = E.verify_run(V, a.run_dir)
        print("VERIFIED" if ok else "VERIFICATION FAILED")
        return 0 if ok else 2
    if a.cmd == "compare":
        return compare(E, V, a)
    return execute(E, V, a, predictor_factory)


if __name__ == "__main__":
    raise SystemExit(main())
