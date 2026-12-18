#!/usr/bin/env python3
"""P2-PREFREEZE-01 package builder (v1). Metadata only: reads the candidate list, the specification, study.yaml, Phase-1
per-subject metrics, the revision-7 planning files and the p2plan code. Opens NO recording, runs NO model, screens NO subject.
Writes one new directory with: p2_prefreeze_review.md, p2_protocol_freeze_candidate.yaml, p2_allocation_manifest.json,
p2_provenance_checks.json, p2_prefreeze_SHA256SUMS.txt (+ allocation lists and test output). Never sets status FROZEN."""
import argparse, datetime as dt, hashlib, json, os, secrets, subprocess, sys
import yaml, pandas as pd, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p2_allocate as A, p2_conditions as C, p2_plan as P, p2_guard, p2_rules

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True); ap.add_argument("--spec", required=True); ap.add_argument("--study", required=True)
    ap.add_argument("--per-subject", required=True); ap.add_argument("--deliverables", required=True, help="folder with rev-7 p2_* planning files")
    ap.add_argument("--curve-csv", required=True, help="combined simulation curve CSV"); ap.add_argument("--out-root", required=True)
    ap.add_argument("--run-tests", action="store_true")
    ap.add_argument("--phase1-inputs", default="", help="phase1_inputs.csv (sha 3527c6dc...) needed by two planning tests")
    a = ap.parse_args()
    out = os.path.join(a.out_root, f"p2_prefreeze_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False); now = dt.datetime.now(dt.timezone.utc).isoformat()
    # 1 allocation preparation (candidate list only)
    r = A.prepare(A.read_candidates(a.candidates))
    assert r["checks"]["zero_overlap_reserve_screening"] and r["checks"]["pilots_excluded"] and r["checks"]["deterministic_and_input_order_independent"]
    for n, s in (("reserve_ids.txt", r["reserve"]), ("screening_order.txt", r["screening"]), ("pilots.txt", sorted(r["pilots"]))):
        with open(os.path.join(out, n), "x", newline="\n") as f: f.write(A.render(s))
    alloc = {"version": A.VERSION, "created_utc": now, "recordings_accessed": 0, "candidate_sha256": A.EXPECTED_CANDIDATE_SHA, "seed": r["seed"],
             "generator": r["generator"], "numpy_version": r["numpy_version"], "n_candidates": r["pool_size"] + 5, "n_pool_after_pilots": r["pool_size"],
             "n_reserve": 500, "n_screening": 880, "n_batches": len(r["batches"]), "hashes": r["hashes"], "checks": r["checks"],
             "file_sha256": {n: sha(os.path.join(out, n)) for n in ("reserve_ids.txt", "screening_order.txt", "pilots.txt")}}
    json.dump(alloc, open(os.path.join(out, "p2_allocation_manifest.json"), "x"), indent=2)
    # 2 conditions and hypotheses against the specification
    grids = yaml.safe_load(open(a.study))["grids"]; plan = C.plan(a.spec, grids); H = P.hypotheses(a.spec, grids)
    cids = {c["cid"] for c in plan["conditions"]}
    # 3 reproduce closed-form N for all twelve from archived per-subject data
    X, names, subs = P.load_per_subject(a.per_subject, H)
    mu, sd = X.mean(0), X.std(0, ddof=1); se = P.boot_se(X, 2000, 20261014)
    cf = [{"hypothesis": nm, "N_80": P.closed_form_N(mu[i], sd[i], se[i], 1.0, 1.25, 0.80)} for i, nm in enumerate(names)]
    csvN = pd.read_csv(os.path.join(a.deliverables, "p2_power_by_hypothesis.csv"))
    csvN["hypothesis"] = csvN.target + "_" + csvN.param
    cmp_ = {c["hypothesis"]: [c["N_80"], float(csvN.set_index("hypothesis").N_required_80pct[c["hypothesis"]])] for c in cf}
    curve = pd.read_csv(a.curve_csv); dif = (curve.power_simulated - curve.power_normal_approx).abs()
    # 4 tests
    tests = {"executed": False}
    if a.run_tests:
        t = subprocess.run([sys.executable, "-m", "pytest", os.path.join(HERE, "tests"), "-q", "-p", "no:cacheprovider"], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", P2_SPEC=a.spec, P2_STUDY=a.study, P2_INPUTS=a.phase1_inputs))
        open(os.path.join(out, "p2_prefreeze_test_output.txt"), "x").write(t.stdout + t.stderr)
        tests = {"executed": True, "returncode": t.returncode, "summary": (t.stdout.strip().splitlines() or [""])[-1]}
    code = ["p2_plan.py", "p2_allocate.py", "p2_rules.py", "p2_target_feasibility.py", "p2_conditions.py", "p2_guard.py", "p2_prefreeze_build.py",
            "tests/test_p2.py", "tests/test_p2_rules.py", "tests/test_p2_prefreeze.py"]
    inputs = {"specification": a.spec, "study_yaml": a.study, "candidate_list": a.candidates, "phase1_per_subject_metrics": a.per_subject,
              "simulation_curves": a.curve_csv, **{f"planning/{f}": os.path.join(a.deliverables, f) for f in sorted(os.listdir(a.deliverables)) if f != "p2_manifest.json"},
              **{f"code/{f}": os.path.join(HERE, f) for f in code if os.path.isfile(os.path.join(HERE, f))}}
    prov = {"created_utc": now, "inputs": {k: {"path": v, "sha256": sha(v)} for k, v in inputs.items()},
            "specification_sha256_expected": "367e509725f84e3136f2cb9b44e9a7b71c29716205284f747cc2d4d0dee3eac8",
            "specification_ok": sha(a.spec) == "367e509725f84e3136f2cb9b44e9a7b71c29716205284f747cc2d4d0dee3eac8",
            "candidate_list_ok": sha(a.candidates) == A.EXPECTED_CANDIDATE_SHA, "conditions": {k: v for k, v in plan.items() if k != "conditions"},
            "hypothesis_levels_on_grid": all(P.cid(h["param"], h["level"]) in cids for h in H),
            "closed_form_reproduction": {"all_match": all(v[0] == v[1] for v in cmp_.values()), "recomputed_vs_csv": cmp_,
                                         "note": "SE is the 2,000-rep bootstrap SD (seed 20261014); exact equality expected"},
            "simulation_vs_normal": {"max_abs_diff": float(dif.max()), "cells": int(len(dif)), "n_values": sorted(int(x) for x in curve.N.unique())},
            "tests": tests, "manifest_note": "p2_manifest.json (earlier revisions) was a self-inclusive list built over a folder that later gained revision copies; "
            "it is superseded by p2_prefreeze_SHA256SUMS.txt, which lists exact frozen inputs and excludes itself."}
    json.dump(prov, open(os.path.join(out, "p2_provenance_checks.json"), "x"), indent=2, default=str)
    # 5 freeze candidate protocol
    y = yaml.safe_load(open(os.path.join(a.deliverables, "p2_protocol_draft.yaml")))
    y["status"] = "FREEZE_CANDIDATE_NOT_FROZEN"; y["version"] = 4
    cr = y.get("eligibility", {}).get("case_rule", {})
    if "not an unchanged Phase-1 rule" in cr:      # YAML artifact of the rev-7 draft: an unquoted colon split one sentence into two keys
        cr.pop("note", None); cr.pop("not an unchanged Phase-1 rule", None)
        cr["scope_note"] = "prospective Phase-2 restriction; not an unchanged Phase-1 rule"
    y["allocation"] = {"method": alloc["generator"], "numpy_version": alloc["numpy_version"], "seed": alloc["seed"], "hashes": alloc["hashes"],
                       "n_reserve": 500, "n_screening": 880, "batch_size": 50, "note": "hashes of the exact ordered lists; the frozen-protocol allocation must reproduce them"}
    y["execution_plan"] = {
        "conditions": {"count": 37, "clean": 1, "degraded": 36, "grids": {p: list(map(float, plan_g)) for p, plan_g in
                       {"lpf_hz": grids["lpf_hz"], "hpf_hz": grids["hpf_hz"], "snr_db": grids["snr_db"], "fs_hz": grids["fs_hz"], "bits": grids["bits"], "clip_rel": grids["clip_rel"]}.items()},
                       "noise_repetitions": 5, "excluded_extension_fs_hz": [20.0, 16.0, 12.5, 10.0], "source": "Specification v2.0 grids, equal to config/study.yaml",
                       "primary_tests": "only the 12 hypotheses; other levels are descriptive and cannot change hypothesis levels or acceptance criteria"},
        "calibration_modes": {"primary": ["calibration_free", "one_point_earliest_segment"], "headline_and_hypothesis_mode": "calibration_free",
                              "exploratory_oracle": "one_point_representative_ORACLE (upper bound only; never a deployable result)"},
        "secondary_metrics": {"reported_descriptively": plan["secondary_metrics"], "numeric_acceptance_limits": "none added"},
        "forward_passes": {"per_subject": plan["forward_passes_per_subject"], "at_N_458": plan["forward_passes_total_at_N"]}}
    yaml.safe_dump(y, open(os.path.join(out, "p2_protocol_freeze_candidate.yaml"), "x"), sort_keys=False, width=140)
    # 6 review + SHA256SUMS
    rev = f"""# P2-PREFREEZE-01 review (generated {now})
Status: freeze CANDIDATE. Not frozen. No recording opened, no model run, no screening.

| Check | Result |
|---|---|
| Specification hash | {prov['specification_ok']} |
| Candidate list hash | {prov['candidate_list_ok']} |
| 37 conditions (1 clean + 36), grids equal study.yaml | {plan['n_conditions']} / mismatches {plan['study_yaml_grid_mismatches']} |
| All 12 hypothesis levels on the grid | {prov['hypothesis_levels_on_grid']} |
| Closed-form N reproduced for all 12 | {prov['closed_form_reproduction']['all_match']} |
| Simulation vs normal approximation, max difference | {prov['simulation_vs_normal']['max_abs_diff']:.3f} over {prov['simulation_vs_normal']['cells']} cells |
| Allocation: pool / reserve / screening / batches | {alloc['n_pool_after_pilots']} / {alloc['n_reserve']} / {alloc['n_screening']} / {alloc['n_batches']} |
| Allocation self-checks | {alloc['checks']} |
| Tests | {'PASS' if tests.get('returncode')==0 else 'FAIL or not run'}: {tests} |

Allocation hashes (embedded in the candidate protocol): reserve `{r['hashes']['reserve_ids_sha256']}`, screening order `{r['hashes']['screening_order_sha256']}`.
Freeze sequence: (1) PI reviews this package; (2) PI sets `status: FROZEN` in a copy of the candidate and records its SHA-256; (3) `p2_allocate.py execute` must reproduce the embedded hashes; (4) screening opens recordings only through `p2_guard.RecordingGate`.
Decisions unchanged: 12 hypotheses and levels, N_target 458, k=1, f=1.25, 80% power, 2,000 bootstrap reps (seed 20261014), spec_literal seeds, reserve 500, seed 20261116, D12 rule.
Not covered: simulation was not re-executed here (needs the archived per-subject file; the closed form and curve consistency were re-checked); the 45 torch-dependent Phase-1 tests were not run.
"""
    open(os.path.join(out, "p2_prefreeze_review.md"), "x").write(rev)
    lines = [f"{sha(os.path.join(out, f))}  {f}" for f in sorted(os.listdir(out)) if f != "p2_prefreeze_SHA256SUMS.txt"]
    lines += [f"{v['sha256']}  [input] {k}" for k, v in prov["inputs"].items()]
    open(os.path.join(out, "p2_prefreeze_SHA256SUMS.txt"), "x").write("\n".join(lines) + "\n")
    print(rev); print("Output:", out)

if __name__ == "__main__":
    main()
