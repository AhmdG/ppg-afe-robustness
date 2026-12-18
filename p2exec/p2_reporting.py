#!/usr/bin/env python3
"""P2-REPORT-01 (v1.0): reporting obligations of Specification v2.0 for the locked Phase-2 results. Read-only.

Subcommands (each writes a new folder; nothing locked is changed):
  inband-reading  From the locked assembled + analysis folders only (opens NO recording):
                  * in-band pulsatile SNR next to SNR_added (spec NOISE_DEFINITION), using the package's
                    analysis.reading_report.inband_snr_table on the run's subject_reference.csv (458 subjects);
                  * the spec's READING RULE table at the 1 mmHg tolerated levels (package reading_table, unchanged);
                  * the same three review flags at the 12 hypothesis cells (descriptive; same definitions);
                  * the E0 model-integrity gate items (b), (c), (d) on the Phase-2 clean data.
  lineage         G0 lineage gate for the 458-subject cohort (spec LINEAGE_GATE). Reads ONLY the Subset/Subject
                  identifier field of every VitalDB_*_Subset.mat in --subset-dir (pinned hashes where DATA-GATE-06
                  recorded them); opens no Phase-2 recording. Uses the package's person_id / read_subject_field /
                  lineage functions unchanged. Exit 0 if G0 items 1-2 pass and no subset contains a cohort person.
Console output: counts and statistics only, never identifiers. Exit 2 = refused or a gate failed (returns to the PI).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import datetime as dt
import glob
import hashlib
import importlib
import io
import json
import os
import secrets
import types

VERSION = "p2_reporting/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED_SCREEN_V11 = "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657"
EXPECTED = {
    "analysis_manifest_sha256": "c95eda852190ed3731b0d401ee1a45c3edf9548dc2d7fa350a1892a187f1b12f",
    "assembled_manifest_sha256": "dfb7673cfe10779791734900ba4bde2ad11c0fb61e961cd2c4cebc76a57fd05d",
    "selected_cohort_sha256": "fbc45cacbcbc8df32d307f55d1bf1b82e73e0335c037b5c3742c538fcfd4c90b",
}
PKG_PINS = {
    "analysis/reading_report.py": "97a9dddea25b7dea7e65c4bd91a298ac7092d22ff35c3186602ce8ab2c84752e",
    "analysis/sensitivity_compare.py": "b5efec7d24a067c12514d3ebb5bd64192dbdeeb35112dbdb3c2ab319cd57e26e",
    "experiments/sensitivity.py": "edebc630205aa4d7824ba4f53d63af42950dcb2c055760fc9462e95fdf7850e2",
    "provenance.py": "b3e23da2fb5ab68b5a3bab05fde86ff391e0797fa62fbdffed1399284c3fc37d",
    "tools/check_subject_overlap.py": "aa7792478859e6961061eb05c1643164cc4ab241cd66f44d89df2b6463c358b4",
    "config/study.yaml": "036d05ffe920cadd5763fdf1e1bcd88eaa5b2eedbb16978912ba4b7ca75f5caf",
}
SUBSET_PINS = {   # DATA-GATE-06 anchors (report Appendix A)
    "VitalDB_Train_Subset.mat": "20f19685b67a17fff6673743114cb17345a959d02367553ceea3cf560b14d002",
    "VitalDB_CalFree_Test_Subset.mat": "f0dffa676987124cdca00d46ae88fd4d8bf7f6ac411e6cdb36b98ff8bcf4a00a",
    "VitalDB_AAMI_Cal_Subset.mat": "bc68fc239d3809f20cda01bb55eeae7aee88912f8143e0c4cde18d9c4384dcde",
}
N_COHORT = 458
HYP = {"SBP": {"lpf_hz": 4, "hpf_hz": 0.1, "snr_db": 15, "fs_hz": 25, "bits": 5, "clip_rel": 0.8},
       "DBP": {"lpf_hz": 4, "hpf_hz": 0.25, "snr_db": 10, "fs_hz": 25, "bits": 4, "clip_rel": 0.7}}


class Refused(RuntimeError):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_v(p2screen_dir):
    p = os.path.join(p2screen_dir, "p2_screen_v1_1.py")
    src = open(p, "rb").read()
    if hashlib.sha256(src).hexdigest() != EXPECTED_SCREEN_V11:
        raise Refused("p2_screen_v1_1.py hash mismatch")
    loaded = sys.modules.get("p2_screen_v1_1")
    if loaded is not None and os.path.realpath(getattr(loaded, "__file__", "")) == os.path.realpath(p):
        return loaded
    mod = types.ModuleType("p2_screen_v1_1")
    mod.__file__ = p
    sys.modules["p2_screen_v1_1"] = mod
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


def pkg_import(pkg_root, modname, rels):
    pkg_root = os.path.realpath(pkg_root)
    for rel in rels:
        if sha_file(os.path.join(pkg_root, rel)) != PKG_PINS[rel]:
            raise Refused(f"package file {rel} differs from its pinned hash")
    parent = os.path.dirname(pkg_root)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    m = importlib.import_module(modname)
    if not os.path.realpath(m.__file__).startswith(pkg_root + os.sep):
        raise Refused(f"{modname} not loaded from --pkg-root")
    return m


def verified(V, d):
    with contextlib.redirect_stdout(io.StringIO()):
        return V.verify(d) == 0


def new_dir(out_root, prefix):
    d = os.path.join(os.path.realpath(out_root), f"{prefix}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(d, exist_ok=False)
    return d


# ------------------------------------------------------------------------------------------------ inband + reading
def hypothesis_flags(macro, thr=1.0):
    """Same three review flags as reading_report.reading_table, evaluated at the 12 hypothesis cells (descriptive)."""
    rows = []
    for t, cells in HYP.items():
        clean = macro[(macro.cid == "clean") & (macro["mode"] == "cf") & (macro.target == t)].iloc[0]
        for p, lv in cells.items():
            x = macro[(macro.cid == f"{p}={float(lv):g}") & (macro["mode"] == "cf") & (macro.target == t)].iloc[0]
            flags = []
            if not x.delta_centered < thr:
                flags.append("centered_rule_not_met")
            if x.dpearson_hi < 0:
                flags.append("pearson_drop_CI_excludes_0")
            if x.pred_std < clean.pred_std:
                flags.append("pred_std_below_clean")
            rows.append(dict(target=t, param=p, level=lv, delta_mae=x.delta_mae, delta_hi=x.delta_hi,
                             delta_centered=x.delta_centered, dcentered_hi=x.dcentered_hi, delta_pearson=x.delta_pearson,
                             dpearson_lo=x.dpearson_lo, dpearson_hi=x.dpearson_hi,
                             pred_std_rel_change=x.pred_std / clean.pred_std - 1.0, bias_change=x.bias - clean.bias,
                             review_flags=";".join(flags), reading_rule="review" if flags else "no_flag"))
    import pandas as pd
    return pd.DataFrame(rows)


def e0_gate(e0):
    out = {}
    for t in ("SBP", "DBP"):
        d = e0[t]
        out[t] = {"mae_cf": d["mae_cf"], "constant_baseline_mae": d["mae_constant_median_baseline"],
                  "improvement_over_constant_pct": (100.0 * (1.0 - d["mae_cf"] / d["mae_constant_median_baseline"])
                                                  if d["mae_constant_median_baseline"] > 0 else None),
                  "item_b_cf_beats_constant": bool(d["cf_beats_constant"]),
                  "item_c_within_subject_pearson": d["pearson_within_subject_macro"],
                  "item_c_pearson_positive": bool(d["pearson_within_subject_macro"] > 0),
                  "item_c_pred_std": d["pred_std"], "item_c_label_std": d["label_std"],
                  "item_c_spread_non_degenerate": bool(d["pred_std"] > 0)}
    out["phase1_reference_pct"] = {"SBP": "~15", "DBP": "~14"}
    out["item_a_note"] = "Delivery-A reproduction concerns the Phase-1 set; not re-run here"
    return out


def cmd_inband_reading(a):
    import pandas as pd
    import yaml
    V = load_v(a.p2screen_dir)
    asm, an = os.path.realpath(a.assembled), os.path.realpath(a.analysis)
    for d, key in ((asm, "assembled_manifest_sha256"), (an, "analysis_manifest_sha256")):
        if not verified(V, d) or sha_file(os.path.join(d, "run_manifest.json")) != EXPECTED[key]:
            raise Refused(f"{os.path.basename(d)} does not verify or is not the locked result")
    rr = pkg_import(a.pkg_root, "pulsedb_afe.analysis.reading_report",
                    ["analysis/reading_report.py", "analysis/sensitivity_compare.py", "experiments/sensitivity.py", "provenance.py"])
    study = yaml.safe_load(open(os.path.join(os.path.realpath(a.pkg_root), "config", "study.yaml")))
    if sha_file(os.path.join(os.path.realpath(a.pkg_root), "config", "study.yaml")) != PKG_PINS["config/study.yaml"]:
        raise Refused("study.yaml differs")
    ref = pd.read_csv(os.path.join(asm, "subject_reference.csv"))
    if len(ref) != N_COHORT or ref.subject.nunique() != N_COHORT or not (ref.ac_rms_inband > 0).all():
        raise Refused(f"subject_reference.csv does not hold {N_COHORT} valid subject references")
    snr = pd.DataFrame(rr.inband_snr_table(ref, [float(x) for x in study["grids"]["snr_db"]]))
    macro = pd.read_csv(os.path.join(an, "summary_macro.csv"))
    tol = pd.read_csv(os.path.join(an, "tolerance_table_descriptive.csv"))
    reading = rr.reading_table(macro, tol, 1.0)
    hflags = hypothesis_flags(macro)
    e0 = e0_gate(json.load(open(os.path.join(an, "e0_diagnostics.json"))))
    out = new_dir(a.out_root, "p2_reporting_inband_reading")
    for name, df in (("inband_snr.csv", snr), ("reading_table_tolerated_1mmHg.csv", reading), ("reading_flags_hypothesis_cells.csv", hflags)):
        with open(os.path.join(out, name), "x", newline="") as f:
            df.to_csv(f, index=False)
    with open(os.path.join(out, "e0_gate.json"), "x") as f:
        json.dump(e0, f, indent=2)
    m = {"version": VERSION, "mode": "inband-reading", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "recordings_opened": 0, "assembled_manifest_sha256": EXPECTED["assembled_manifest_sha256"],
         "analysis_manifest_sha256": EXPECTED["analysis_manifest_sha256"], "package_pins": PKG_PINS,
         "tool_sha256": sha_file(os.path.abspath(__file__)), "outcome": "WRITTEN", "exit_code": 0}
    V.finalize(out, m)
    pd.set_option("display.width", 200)
    print(f"In-band pulsatile SNR (median [IQR] over {N_COHORT} subjects):")
    print(snr.round(2).to_string(index=False))
    print("\nReading-rule flags at the 12 hypothesis cells (descriptive):")
    print(hflags[["target", "param", "level", "delta_mae", "delta_centered", "dcentered_hi", "delta_pearson", "dpearson_hi",
                  "pred_std_rel_change", "bias_change", "reading_rule", "review_flags"]].round(3).to_string(index=False))
    print("\nReading table at the 1 mmHg tolerated levels (package reading_table):")
    cols = [c for c in ("target", "param", "tolerated_level", "is_all", "delta_mae", "delta_centered", "delta_pearson",
                        "pred_std_rel_change", "bias_change", "reading_rule", "review_flags") if c in reading.columns]
    print(reading[cols].round(3).to_string(index=False))
    print("\nE0 gate:", json.dumps({t: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e0[t].items()} for t in ("SBP", "DBP")}, indent=1))
    print("Run folder:", out)
    return 0


# ------------------------------------------------------------------------------------------------ lineage
def cmd_lineage(a):
    V = load_v(a.p2screen_dir)
    ov = pkg_import(a.pkg_root, "pulsedb_afe.tools.check_subject_overlap", ["tools/check_subject_overlap.py"])
    cdir = os.path.realpath(a.cohort_record)
    if not verified(V, cdir) or sha_file(os.path.join(cdir, "selected_cohort.txt")) != EXPECTED["selected_cohort_sha256"]:
        raise Refused("cohort record does not verify or is not the signed cohort")
    cohort = V.read_list(os.path.join(cdir, "selected_cohort.txt"))
    subsets = sorted(glob.glob(os.path.join(os.path.realpath(a.subset_dir), "VitalDB_*_Subset.mat")))
    names = [os.path.basename(p) for p in subsets]
    if "VitalDB_Train_Subset.mat" not in names or "VitalDB_CalFree_Test_Subset.mat" not in names:
        raise Refused(f"Train and CalFree subsets are required in --subset-dir; found {names}")
    cohort_ppl = {ov.person_id(x) for x in cohort}
    per_subset, train, calfree, hashes = {}, None, None, {}
    for p in subsets:
        n = os.path.basename(p)
        h = sha_file(p)
        hashes[n] = h
        if n in SUBSET_PINS and h != SUBSET_PINS[n]:
            raise Refused(f"{n} differs from its DATA-GATE-06 anchor hash")
        subj = ov.read_subject_field(__import__("pathlib").Path(p))
        ppl = {ov.person_id(x) for x in subj}
        hit = sorted(cohort_ppl & ppl)
        per_subset[n] = {"sha256": h, "pinned": n in SUBSET_PINS, "segments": len(subj), "persons": len(ppl),
                         "cohort_persons_in_subset": len(hit), "_ids": hit}
        if n == "VitalDB_Train_Subset.mat":
            train = subj
        if n == "VitalDB_CalFree_Test_Subset.mat":
            calfree = subj
    by_file = {f"{x}.mat": [x] for x in cohort}
    g0 = ov.lineage(train, cohort, sorted(by_file), by_file, calfree)
    any_overlap = any(v["cohort_persons_in_subset"] for v in per_subset.values())
    ok = bool(g0["G0_item1_pass"] and g0["G0_item2_pass"] and not any_overlap)
    out = new_dir(a.out_root, "p2_reporting_lineage")
    with open(os.path.join(out, "lineage.json"), "x") as f:
        json.dump({"cohort_n": len(cohort), "cohort_persons": len(cohort_ppl), "subsets": per_subset, "G0": g0,
                   "item2_basis": "one file per cohort ID; at screening each file had a single SubjectID equal to its filename identity",
                   "all_subsets_disjoint": not any_overlap}, f, indent=2, default=str)
    m = {"version": VERSION, "mode": "lineage", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_opened": 0,
         "subset_files_read": hashes, "selected_cohort_sha256": EXPECTED["selected_cohort_sha256"],
         "tool_sha256": sha_file(os.path.abspath(__file__)), "outcome": "G0_PASS" if ok else "G0_FAIL", "exit_code": 0 if ok else 2}
    V.finalize(out, m)
    view = {n: {k: v for k, v in d.items() if k != "_ids"} for n, d in per_subset.items()}
    print(json.dumps({"cohort_persons": len(cohort_ppl), "subsets": view,
                      "G0_item1_absent_from_training": g0["G0_item1_pass"], "G0_item2_one_file_one_person": g0["G0_item2_pass"],
                      "G0_item3_relation_to_CalFree": g0.get("relation_to_CalFree_test_subset"), "G0_item3_detail": g0.get("relation_detail"),
                      "all_subsets_disjoint": not any_overlap, "outcome": m["outcome"]}, indent=2))
    print("Run folder:", out)
    return m["exit_code"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inband-reading")
    for k in ("--assembled", "--analysis", "--pkg-root", "--p2screen-dir", "--out-root"):
        s.add_argument(k, required=True)
    s = sub.add_parser("lineage")
    for k in ("--subset-dir", "--cohort-record", "--pkg-root", "--p2screen-dir", "--out-root"):
        s.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        return cmd_inband_reading(a) if a.cmd == "inband-reading" else cmd_lineage(a)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
