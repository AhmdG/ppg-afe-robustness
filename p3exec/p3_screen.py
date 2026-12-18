#!/usr/bin/env python3
"""P3-SCREEN-01 v1.0: Phase-3 Stage-3B eligibility screening runner.

Screens the Phase-3 order (580 positions, 12 batches of 50, the last 30) batch by batch, in order, until N_target = 290
eligible subjects are reached, with the UNCHANGED Phase-2 screening code:
  * p2screen/p2_screen_v1_1.py (4bcff5ce..., loaded by hash): screen_file (D-S1 single-window rule + the frozen window
    contract: package scan_subject + recon_pass, >= 52 eligible windows, D12 case rule, SubjectID identity),
    screen_batch (stop at the subject that reaches N_target; per-batch unresolved limit 5 %; target unreachable),
    self_check, Code (hash-pinned p2plan + package modules), AuditLog, finalize, verify, atime_check;
  * p2plan/p2_guard.py RecordingGate, unchanged, built by p3_gate.py with the Phase-3 mapping (see p3_gate.py).
New here is only what is tied to Phase 3: the preflight against p3_protocol_FROZEN.yaml, the F3B freeze note and the
Phase-3 order; the batch bookkeeping under p3_* folder names; `select`, which writes the Phase-3 cohort record.

Subcommands
  dry-run  --batch b   preflight + synthetic self-check + gate authorization of batch b (stat only). Opens NO recording.
  screen   --batch b   preflight, then screens batch b in order. Requires batches 1..b-1 completed and verified.
  select               after STOP_N_TARGET_REACHED: verifies every batch run and writes the cohort record (the 290 selected
                       subjects in screening order + final status of every screened position). Opens NO recording.
  verify   --run-dir   SHA256SUMS + audit-log hash chain (P2-SCREEN-01 verify, unchanged).
  atime-check          P2-SCREEN-01 atime_check, unchanged (stat only; counts only).
Console output: counts only, never identifiers. Run folders hold identifiers where the Phase-2 records did
(subject_status.csv, audit_log.jsonl, the cohort record); they stay on the PI's machine.
Never overwrites: every invocation creates a new folder; files are opened with mode 'x'.
Exit codes (as P2-SCREEN-01): 0 batch completed / dry run ok / selected; 10 N_target reached; 11 unresolved limit exceeded;
12 target unreachable within the 580; 2 refused or unexpected (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import importlib.util
import inspect
import io
import json
import os
import platform
import re
import secrets
import traceback
import types

VERSION = "p3_screen/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = {
    "p2_screen_v1_1.py": "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657",
    "p3_gate.py": "73f8067e39c23c10d3a636db5993aa6c6a15469b350229f5c5fe48ad1597892f",
    "protocol_sha256": "10fa1e496968bfde5d7f908c26b7031f250299154c1e86dcaac73e0c7a773a32",
    "spec_v3_sha256": "30b736608ef1e3c8361389ed873e657961626cf658d9306f4623f55c3eea17c6",
    "decision_note_sha256": "c275d7d67676ddee2cad5eca972d2030c7e63f36a39e7b6818ba8f5a6c3cac58",
}
RULES = {"N_target": 290, "pool": 580, "screening_batch_size": 50, "n_batches": 12, "last_batch_size": 30,
         "subject_minimum_eligible_windows": 52, "maximum_unresolved_fraction": 0.05}
DECISION_IDS = ("D-S1", "D-S2")
BATCHES = tuple(range(1, 13))
RUN_PREFIX = "p3_screen_b"


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ pinned loading
def _load_pinned(path, name, want):
    with open(path, "rb") as f:
        src = f.read()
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


def load_V(p2screen_dir):
    return _load_pinned(os.path.join(p2screen_dir, "p2_screen_v1_1.py"), "p2_screen_v1_1", EXPECTED["p2_screen_v1_1.py"])


def load_G():
    return _load_pinned(os.path.join(HERE, "p3_gate.py"), "p3_gate", EXPECTED["p3_gate.py"])


def own_files(V):
    return {n: V.sha_file(os.path.join(HERE, n)) for n in ("p3_screen.py", "p3_gate.py")}


# ------------------------------------------------------------------------------------------------ preflight
def env_checks(a, V, code, P, chk):
    """Environment and package checks, as in P2-SCREEN-01 preflight (numpy version, Exp1 frozen record, preprocessing)."""
    import numpy as np
    import yaml
    want_np = str(P["allocation"]["numpy_version"])
    if np.__version__ != want_np:
        raise Refused(f"numpy {np.__version__} != {want_np} recorded in the Phase-3 protocol")
    ex = json.load(open(a.exp1_frozen))
    fa = ex.get("frozen_algorithm_files")
    if not isinstance(fa, dict) or not fa:
        raise Refused("Exp1 PROTOCOL_FROZEN.json has no frozen_algorithm_files map")
    mism = [rel for rel, exp in V.EXPECTED_PKG.items() if rel in fa and fa[rel] != exp]
    if mism:
        raise Refused(f"package files differ from the Exp1 frozen record: {mism}")
    chk["exp1_frozen_record"] = {"sha256": V.sha_file(a.exp1_frozen), "files_covered": [r for r in V.EXPECTED_PKG if r in fa]}
    p, _ = V.params_and_filter(code)
    sig = inspect.signature(code.digital_filter.make_bandpass_sos).parameters
    fd = (sig["order"].default, sig["rs"].default, tuple(sig["band_hz"].default))
    for rel in V.PKG_CONFIGS:
        cfg = yaml.safe_load(open(os.path.join(code.pkg_root, rel)))
        pp, cx = cfg["preprocessing"], cfg["context"]
        f = pp["filter"]
        want = (float(pp["fs"]), int(pp["segment_length"]), int(cx["segments_per_side"]), float(cx["timestamp_tol_factor"]),
                int(cx["require_nl_ge"]), int(cx["require_nr_ge"]), float(pp["minmax_degenerate_threshold"]),
                (int(f["order"]), float(f["stopband_db"]), tuple(float(x) for x in f["band_hz"])), float(pp["wave_rmse_threshold"]))
        have = (p.fs, p.win, p.flank, p.tol_factor, p.min_left, p.min_right, p.minmax_eps,
                (int(fd[0]), float(fd[1]), tuple(float(x) for x in fd[2])), float(code.feas.WAVE_RMSE))
        if want != have or f.get("type") != "cheby2":
            raise Refused(f"{rel}: preprocessing/context differ from the package defaults")
    if not (p.win == 1250 and p.flank == 4 and p.tol_factor == 0.05 and code.feas.WAVE_RMSE == 1e-3):
        raise Refused("package parameters differ from the eligibility contract")
    chk["params"] = {"fs": p.fs, "win": p.win, "flank": p.flank, "tol_factor": p.tol_factor, "wave_rmse_threshold": code.feas.WAVE_RMSE}


def preflight(a, V, G, code, chk, mine):
    import yaml
    # Phase-3 protocol (the gate's protocol file)
    psha = V.sha_file(a.protocol)
    if psha != EXPECTED["protocol_sha256"]:
        raise Refused("p3_protocol_FROZEN.yaml SHA-256 differs from the frozen value")
    txt = open(a.protocol, encoding="utf-8").read()
    if not re.search(r"^status:\s*FROZEN\s*$", txt, re.M):
        raise Refused("protocol status is not FROZEN")
    P = yaml.safe_load(txt)
    sel = P["selection"]
    got = {k: sel[k] for k in ("N_target", "pool", "screening_batch_size", "n_batches", "last_batch_size",
                               "subject_minimum_eligible_windows", "maximum_unresolved_fraction")}
    if got != RULES:
        raise Refused(f"protocol selection values differ from the runner's expectation: {got}")
    if P["governing_contract"]["sha256"] != EXPECTED["spec_v3_sha256"]:
        raise Refused("protocol does not cite the frozen Specification v3.0")
    h = P["allocation"]["hashes"]
    if (h["p3_screening_order_sha256"], h["pool_sorted_sha256"], h["phase2_screening_order_sha256"], h["phase2_pilots_sha256"]) != \
            (G.P3_ORDER_SHA256, G.P3_POOL_SORTED_SHA256, G.P2_ORDER_SHA256, G.P2_PILOTS_SHA256):
        raise Refused("protocol allocation hashes differ from the gate's frozen values")
    if P["eligibility"]["screening_decisions_note"]["sha256"] != EXPECTED["decision_note_sha256"]:
        raise Refused("protocol cites another screening-decisions note")
    chk["protocol"] = {"path": os.path.realpath(a.protocol), "sha256": psha, "status": "FROZEN", "rules": got}
    # F3B freeze note: the freeze record of the protocol; must cite it and this code, and be complete
    note = open(a.freeze_note, encoding="utf-8").read()
    missing = [n for n, v in (("protocol", psha), ("p3_screen.py", mine["p3_screen.py"]), ("p3_gate.py", mine["p3_gate.py"]),
                              ("spec v3.0", EXPECTED["spec_v3_sha256"])) if v not in note]
    if missing:
        raise Refused(f"F3B note does not cite the SHA-256 of: {missing}")
    if re.search(r"\[PI[:\]]", note):
        raise Refused("F3B note still has unfilled PI fields")
    chk["freeze_note"] = {"path": os.path.realpath(a.freeze_note), "sha256": V.sha_file(a.freeze_note)}
    # screening-decisions note D-S1 / D-S2 (Phase 2, signed, unchanged)
    dn = open(a.decision_note, encoding="utf-8").read()
    if V.sha_file(a.decision_note) != EXPECTED["decision_note_sha256"] or not all(d in dn for d in DECISION_IDS):
        raise Refused("screening-decisions note differs from c275d7d6... or does not cite D-S1 and D-S2")
    chk["decision_note"] = {"sha256": EXPECTED["decision_note_sha256"]}
    # lists (counts only) and the order file's read-only state
    if os.access(a.order, os.W_OK):
        raise Refused("p3_screening_order.txt is writable: make its folder read-only first")
    L = G.load_lists(V, a.order, a.allocation_dir)
    chk["lists"] = L["counts"]
    env_checks(a, V, code, P, chk)
    # recordings folder: the candidate folder, names only
    rd = os.path.realpath(a.recordings_dir)
    if os.path.basename(rd) in V.FORBIDDEN_DIR_NAMES or os.path.basename(rd) != V.CANDIDATE_DIR_NAME:
        raise Refused(f"recordings dir must be {V.CANDIDATE_DIR_NAME}")
    stems = {os.path.splitext(n)[0] for n in os.listdir(rd) if n.endswith(".mat")}
    known = set(L["p3"]) | set(L["p2order"]) | set(L["pilots"])
    if stems - known:
        raise Refused(f"recordings dir holds {len(stems - known)} identities outside the candidate pool")
    chk["recordings_dir"] = {"n_mat": len(stems), "n_p3_missing": len(set(L["p3"]) - stems)}
    return P, L


# ------------------------------------------------------------------------------------------------ batch bookkeeping
def batch_slice(b):
    bs, pool = RULES["screening_batch_size"], RULES["pool"]
    start = (b - 1) * bs
    return start, min(bs, pool - start)


def screen_runs(V, out_root, b):
    """`screen` runs of batch b that opened recordings or whose outcome is unknown (cf. P2-SCREEN-01 prior_screen_runs)."""
    hits = []
    for n in sorted(os.listdir(out_root)):
        if not n.startswith(f"{RUN_PREFIX}{b:02d}_screen_"):
            continue
        mp = os.path.join(out_root, n, "run_manifest.json")
        try:
            m = json.load(open(mp))
            if m.get("recordings_opened", 1) != 0:
                hits.append(n)
        except Exception:                                       # noqa: BLE001 - no or unreadable manifest counts
            hits.append(n)
    return hits


def prior_batches(V, out_root, b, p3):
    selected, summary, rows_all = 0, [], []
    for k in range(1, b):
        runs = screen_runs(V, out_root, k)
        if len(runs) != 1:
            raise Refused(f"batch {k}: expected exactly one screen run, found {len(runs)}")
        rd = os.path.join(out_root, runs[0])
        with contextlib.redirect_stdout(io.StringIO()):
            if V.verify(rd) != 0:
                raise Refused(f"batch {k}: run folder does not verify")
        m = json.load(open(os.path.join(rd, "run_manifest.json")))
        if m.get("version") != VERSION or m.get("mode") != "screen" or m.get("batch") != k:
            raise Refused(f"batch {k}: run is not a {VERSION} screen run of this batch")
        start, size = batch_slice(k)
        with open(os.path.join(rd, "subject_status.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        if [r["subject_id"] for r in rows] != p3[start:start + size]:
            raise Refused(f"batch {k}: status rows do not follow the Phase-3 order")
        if m.get("outcome") != "COMPLETED_BATCH" or any(r["status"] == V.NOT_ASSESSED for r in rows):
            raise Refused(f"batch {k}: ended {m.get('outcome')}, so no later batch may be screened")
        n_sel = sum(r["allocation_state"] == "SELECTED" for r in rows)
        selected += n_sel
        rows_all += rows
        summary.append({"batch": k, "manifest_sha256": V.sha_file(os.path.join(rd, "run_manifest.json")), "n_selected": n_sel})
    return selected, summary, rows_all


# ------------------------------------------------------------------------------------------------ dry-run / screen
def run(a):
    import numpy as np
    V, G = load_V(a.p2screen_dir), load_G()
    if a.batch not in BATCHES:
        print(f"REFUSED: batch must be one of {BATCHES[0]}..{BATCHES[-1]}"); return 2
    out_root = os.path.realpath(a.out_root)
    if not os.path.isdir(out_root):
        print("REFUSED: --out-root does not exist (create it explicitly)"); return 2
    if V.is_within(out_root, a.recordings_dir) or V.is_within(a.recordings_dir, out_root):
        print("REFUSED: --out-root and --recordings-dir must not contain each other"); return 2
    mode = "dryrun" if a.cmd == "dry-run" else "screen"
    run_dir = os.path.join(out_root, f"{RUN_PREFIX}{a.batch:02d}_{mode}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(run_dir, exist_ok=False)
    mine = own_files(V)
    manifest = {"version": VERSION, "mode": mode, "batch": a.batch, "run_dir": run_dir, "started_utc": V.utc(), "args": vars(a),
                "recordings_opened": 0, "runner_files": mine,
                "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}}
    chk, log, rows, outcome, detail, gate, state = {}, None, [], "REFUSED_PREFLIGHT", "", None, {}
    try:
        code = V.Code(a.p2plan_dir, a.pkg_root)
        manifest.update(code=code.components, code_sha256=code.code_sha256)
        import scipy, h5py
        manifest["environment"].update(scipy=scipy.__version__, h5py=h5py.__version__)
        log = V.AuditLog(os.path.join(run_dir, "audit_log.jsonl"), V.sha_file(a.protocol), code.code_sha256)
        log.write("RUN_START", mode, a.batch)
        P, L = preflight(a, V, G, code, chk, mine)
        chk["self_check"] = V.self_check(code, RULES["subject_minimum_eligible_windows"])
        if mode == "screen":
            again = [n for n in screen_runs(V, out_root, a.batch) if n != os.path.basename(run_dir)]
            if again:
                raise Refused(f"batch {a.batch} was already screened (or a run's outcome is unknown): {len(again)} folder(s)")
        later = [b for b in BATCHES if b > a.batch and screen_runs(V, out_root, b)]
        if later:
            raise Refused(f"later batch(es) {later} already have screen runs")
        start, size = batch_slice(a.batch)
        batch_ids = L["p3"][start:start + size]
        prior_sel, prior_sum, _ = prior_batches(V, out_root, a.batch, L["p3"])
        chk["prior_batches"] = {"selected_before_this_batch": prior_sel, "runs": prior_sum}
        if prior_sel >= RULES["N_target"]:
            raise Refused("N_target was already reached by earlier batches")
        gate = G.build_gate(code, a.protocol, chk["protocol"]["sha256"], L, batch_ids, a.recordings_dir)
        chk["gate"] = {"stage_size": len(batch_ids), "stage_list_sha256": V.list_sha(batch_ids), "mapping": "see p3_gate.py"}
        log.write("PREFLIGHT", "ok", a.batch)
        outcome = "PREFLIGHT_OK"
        rd = os.path.realpath(a.recordings_dir)
        if mode == "dryrun":
            for j, sid in enumerate(batch_ids):
                path = gate.path_for(sid)
                link = os.path.islink(path)
                present = os.path.isfile(path) and not link and os.path.dirname(os.path.realpath(path)) == rd
                rows.append({"batch": a.batch, "position_in_batch": j + 1, "screening_position": start + j + 1, "subject_id": sid,
                             "file_present": present, "status": V.NOT_ASSESSED, "eligibility_state": "NOT_ASSESSED",
                             "allocation_state": "SCREENING_POOL", "detail": "link" if link else ""})
                log.write("PATH_AUTHORIZED_STAT_ONLY", "present" if present else "absent_or_link", a.batch, start + j + 1, sid)
            outcome = "DRY_RUN_OK"
            detail = f"{sum(r['file_present'] for r in rows)} of {len(rows)} batch-{a.batch} files present (stat only)"
        else:
            remaining = RULES["pool"] - (start + size)
            rules_vals = {k: RULES[k] for k in ("N_target", "subject_minimum_eligible_windows", "maximum_unresolved_fraction")}
            rows, outcome, detail, n_opened = V.screen_batch(gate, batch_ids, a.batch, start + 1, code, rules_vals, log,
                                                             prior_eligible=prior_sel, positions_after_batch=remaining, state=state)
            manifest["recordings_opened"] = n_opened
    except Exception as e:                                       # noqa: BLE001 - every failure returns to the PI
        outcome = "REFUSED_PREFLIGHT" if outcome == "REFUSED_PREFLIGHT" else "STOP_UNEXPECTED"
        detail = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        if mode == "screen" and state.get("rows"):
            rows, manifest["recordings_opened"] = state["rows"], state.get("n_opened", 0)
    except KeyboardInterrupt:
        outcome, detail = "STOP_UNEXPECTED", "interrupted"
        if mode == "screen" and state.get("rows"):
            rows, manifest["recordings_opened"] = state["rows"], state.get("n_opened", 0)
    if log is not None:
        log.write("RUN_END", outcome, a.batch, reason_codes=[detail[:300]] if detail else [])
        manifest["audit_log"] = {"lines": log.n, "last_line_sha256": log.prev}
        log.close()
    if rows:
        V.write_csv(os.path.join(run_dir, "subject_plan.csv" if mode == "dryrun" else "subject_status.csv"), rows)
    by_status, by_state = {}, {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_state[r["eligibility_state"]] = by_state.get(r["eligibility_state"], 0) + 1
    n_sel = sum(r.get("allocation_state") == "SELECTED" for r in rows)
    counts = {"n_rows": len(rows), "by_status": by_status, "by_eligibility_state": by_state, "n_selected": n_sel,
              "n_selected_cumulative": chk.get("prior_batches", {}).get("selected_before_this_batch", 0) + n_sel,
              "gate_paths_issued": len(gate.opened) if gate is not None else 0}
    if mode == "screen" and outcome == "STOP_N_TARGET_REACHED":
        start, size = batch_slice(a.batch)
        n_not_assessed = sum(r["status"] == V.NOT_ASSESSED for r in rows)
        counts["phase3_reserve_positions_never_opened"] = n_not_assessed + RULES["pool"] - (start + size)
    manifest.update(finished_utc=V.utc(), outcome=outcome, exit_code=V.EXIT.get(outcome, 2), stop_detail=detail, checks=chk, counts=counts)
    V.finalize(run_dir, manifest)
    print(json.dumps({"outcome": outcome, "exit_code": manifest["exit_code"], "detail": re.sub(r"p\d{6}", "p######", detail),
                      "counts": counts, "recordings_opened": manifest["recordings_opened"]}, indent=2))
    print("Run folder:", run_dir)
    return manifest["exit_code"]


# ------------------------------------------------------------------------------------------------ select
def select(a):
    V, G = load_V(a.p2screen_dir), load_G()
    out_root = os.path.realpath(a.out_root)
    try:
        if V.sha_file(a.protocol) != EXPECTED["protocol_sha256"]:
            raise Refused("p3_protocol_FROZEN.yaml SHA-256 differs from the frozen value")
        L = G.load_lists(V, a.order, a.allocation_dir)
        stop_b = None
        for b in BATCHES:
            runs = screen_runs(V, out_root, b)
            if not runs:
                break
            if len(runs) != 1:
                raise Refused(f"batch {b}: {len(runs)} screen runs")
            m = json.load(open(os.path.join(out_root, runs[0], "run_manifest.json")))
            if m.get("outcome") == "STOP_N_TARGET_REACHED":
                stop_b = b
                break
        if stop_b is None:
            raise Refused("no batch ended with STOP_N_TARGET_REACHED")
        if any(screen_runs(V, out_root, b) for b in BATCHES if b > stop_b):
            raise Refused("screen runs exist after the stopping batch")
        sel_before, summary, rows = prior_batches(V, out_root, stop_b, L["p3"])
        rd = os.path.join(out_root, screen_runs(V, out_root, stop_b)[0])
        with contextlib.redirect_stdout(io.StringIO()):
            if V.verify(rd) != 0:
                raise Refused(f"batch {stop_b}: run folder does not verify")
        m = json.load(open(os.path.join(rd, "run_manifest.json")))
        if m.get("version") != VERSION or m.get("mode") != "screen" or m.get("batch") != stop_b:
            raise Refused(f"batch {stop_b}: not a {VERSION} screen run")
        start, size = batch_slice(stop_b)
        with open(os.path.join(rd, "subject_status.csv"), newline="") as f:
            last = list(csv.DictReader(f))
        if [r["subject_id"] for r in last] != L["p3"][start:start + size]:
            raise Refused(f"batch {stop_b}: status rows do not follow the Phase-3 order")
        summary.append({"batch": stop_b, "manifest_sha256": V.sha_file(os.path.join(rd, "run_manifest.json")),
                        "n_selected": sum(r["allocation_state"] == "SELECTED" for r in last)})
        rows += last
        selected = [r["subject_id"] for r in rows if r["allocation_state"] == "SELECTED"]
        if len(selected) != RULES["N_target"] or len(set(selected)) != len(selected):
            raise Refused(f"{len(selected)} SELECTED subjects, expected {RULES['N_target']}")
        if any(r["allocation_state"] == "SELECTED" and r["eligibility_state"] != "ELIGIBLE" for r in rows):
            raise Refused("a SELECTED subject is not ELIGIBLE")
    except (Refused, OSError, KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"REFUSED: {re.sub(r'p[0-9]{6}', 'p######', str(e))}")
        return 2
    out = os.path.join(out_root, f"p3_cohort_record_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "selected_cohort.txt"), "x", newline="\n") as f:
        f.write("\n".join(selected) + "\n")
    V.write_csv(os.path.join(out, "final_status.csv"), rows)
    by_state = {}
    for r in rows:
        by_state[r["eligibility_state"]] = by_state.get(r["eligibility_state"], 0) + 1
    last_pos = max(int(r["screening_position"]) for r in rows if r["status"] != V.NOT_ASSESSED)
    counts = {"n_selected": len(selected), "positions_with_status": len(rows), "by_eligibility_state": by_state,
              "last_screened_position": last_pos, "phase3_reserve_positions_never_opened": RULES["pool"] - last_pos,
              "stopping_batch": stop_b}
    man = {"version": VERSION, "mode": "select", "created_utc": V.utc(), "recordings_opened": 0, "runner_files": own_files(V),
           "protocol_sha256": EXPECTED["protocol_sha256"], "batch_runs": summary, "counts": counts,
           "selected_cohort_sha256": V.list_sha(selected), "outcome": "SELECTED", "exit_code": 0}
    V.finalize(out, man)
    print(json.dumps({"outcome": "SELECTED", "counts": counts, "selected_cohort_sha256": man["selected_cohort_sha256"]}, indent=2))
    print("Run folder:", out)
    return 0


# ------------------------------------------------------------------------------------------------ cli
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dry-run", "screen"):
        s = sub.add_parser(name)
        s.add_argument("--batch", type=int, required=True)
        for k in ("--protocol", "--freeze-note", "--decision-note", "--order", "--allocation-dir", "--exp1-frozen",
                  "--p2plan-dir", "--p2screen-dir", "--pkg-root", "--recordings-dir", "--out-root"):
            s.add_argument(k, required=True)
    s = sub.add_parser("select")
    for k in ("--protocol", "--order", "--allocation-dir", "--p2screen-dir", "--out-root"):
        s.add_argument(k, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--p2screen-dir", required=True)
    v.add_argument("--run-dir", required=True)
    t = sub.add_parser("atime-check")
    for k in ("--p2screen-dir", "--run-dir", "--recordings-dir"):
        t.add_argument(k, required=True)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "verify":
        return load_V(a.p2screen_dir).verify(a.run_dir)
    if a.cmd == "atime-check":
        return load_V(a.p2screen_dir).atime_check(a.run_dir, a.recordings_dir)
    if a.cmd == "select":
        return select(a)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
