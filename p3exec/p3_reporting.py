#!/usr/bin/env python3
"""P3-REPORT-01 v1.0: reporting obligations of Specification v3.0 (REPORTED_FOR_EVERY_CELL, WORDING_RULES) for the
signed Stage-3B results. Read-only: reads the locked assembled and analysis folders only; opens NO recording.

Writes one new folder p3_reporting_<UTC>_<hex>/ with:
  inband_snr.csv         in-band pulsatile SNR next to SNR_added (v2.0 NOISE_DEFINITION), computed with the package's
                         analysis.reading_report.inband_snr_table (unchanged, 97a9ddde...) on the run's subject_reference.csv
                         (290 subjects), defaults 0.5-8 Hz and 125 Hz as in Phase 2 (P2-REPORT-01);
  cells_reading.csv      for each of the 16 pre-specified cells (A1-A2, C1-C10, A3, A4, Cd1, Cd2), in its own mode: dMAE and
                         interval, centered dMAE, d_bias, d_pearson, d_pred_std (absolute and relative), and the three
                         descriptive review flags with the Phase-2 definitions (p2_reporting.hypothesis_flags); per D-12 no
                         numerical cut-off is applied and no category is changed;
  e0_gate.json           E0 items (b)-(d) on the clean Stage-3B data (P2-REPORT-01 e0_gate, unchanged), with the Phase-2
                         values of Addendum 1 s.3 for comparison;
  wording.md             SNR and bit-depth sentences in the form required by Addendum 1 s.1-s.2.
Reuses P2-REPORT-01 (p2exec/p2_reporting.py, eb681fda..., pinned) for package import checks, E0 and folder handling.
Console output: statistics only, never identifiers. Exit 2 = refused.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import types

VERSION = "p3_reporting/1.0"
PINS = {
    "p2_reporting.py": "eb681fdad026e2c33412b5c86a149415d989300140c487013a40a6c21ca5b373",
    "protocol": "10fa1e496968bfde5d7f908c26b7031f250299154c1e86dcaac73e0c7a773a32",
    "assembled_manifest": "a00268dd12aff7e5563bf98e02e924c0383d87f23d9f16c571f3ced0aebdb964",
    "analysis_manifest": "ea58ebccb1ea3385021ced37adb608e1af46a99c0d81f5890e415fb9be2f1ce3",
    "selected_cohort": "6c16386d8759b24dad4c5f924f9b78cdebb44589f108fe907a4d867eb7faaeb2",
}
N_TARGET = 290
RR_FILES = ["analysis/reading_report.py", "analysis/sensitivity_compare.py", "experiments/sensitivity.py", "provenance.py"]
PHASE2_E0 = {"source": "P2_RESULTS_ADDENDUM_1_20261123.md s.3 (458 subjects)",
             "SBP": {"mae_cf": 12.85, "constant_baseline_mae": 15.24, "improvement_over_constant_pct": 15.7, "within_subject_pearson": 0.574},
             "DBP": {"mae_cf": 8.27, "constant_baseline_mae": 9.46, "improvement_over_constant_pct": 12.6, "within_subject_pearson": 0.540}}
MODE_WORD = {"cf": "calibration-free", "cal": "one-point-calibrated (earliest segment)"}


class Refused(RuntimeError):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_pinned(path, name, want):
    src = open(path, "rb").read()
    if hashlib.sha256(src).hexdigest() != want:
        raise Refused(f"{os.path.basename(path)} differs from its pinned SHA-256")
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def cells_from_protocol(P):
    out = []
    for fam, f in P["hypotheses"]["families"].items():
        out += [dict(c, family=fam, hypothesis=True) for c in f["cells"]]
    out += [dict(c, family="descriptive", hypothesis=False) for c in P["descriptive"]]
    return out


def cells_reading(macro, cells, thr=1.0):
    """The three Phase-2 review flags (same definitions as p2_reporting.hypothesis_flags), each cell in its own mode."""
    import pandas as pd
    rows = []
    for c in cells:
        sel = lambda cid: macro[(macro.cid == cid) & (macro["mode"] == c["mode"]) & (macro.target == c["target"])]
        x, k = sel(c["cid"]), sel("clean")
        if len(x) != 1 or len(k) != 1:
            raise Refused(f"cell {c['id']} not found exactly once in summary_macro.csv")
        x, k = x.iloc[0], k.iloc[0]
        flags = []
        if not x.delta_centered < thr:
            flags.append("centered_rule_not_met")
        if x.dpearson_hi < 0:
            flags.append("pearson_drop_CI_excludes_0")
        if x.pred_std < k.pred_std:
            flags.append("pred_std_below_clean")
        rows.append(dict(id=c["id"], family=c["family"], hypothesis=c["hypothesis"], target=c["target"], cid=c["cid"],
                         mode=c["mode"], n_subjects=int(x.n_subjects), mae_clean=float(k.mae), delta_mae=float(x.delta_mae),
                         delta_lo=float(x.delta_lo), delta_hi=float(x.delta_hi), delta_centered=float(x.delta_centered),
                         dcentered_lo=float(x.dcentered_lo), dcentered_hi=float(x.dcentered_hi),
                         delta_pearson=float(x.delta_pearson), dpearson_lo=float(x.dpearson_lo), dpearson_hi=float(x.dpearson_hi),
                         bias_clean=float(k.bias), bias_change=float(x.bias - k.bias),
                         pred_std_clean=float(k.pred_std), pred_std_change=float(x.pred_std - k.pred_std),
                         pred_std_rel_change=float(x.pred_std / k.pred_std - 1.0),
                         review_flags=";".join(flags), reading_rule="review" if flags else "no_flag"))
    return pd.DataFrame(rows)


def wording(cr, snr, hyp):
    f = lambda v: f"{v:+.2f}"
    cat = {r["id"]: r["category"] for r in hyp.to_dict("records")}
    L = ["# Stage-3B wording (Addendum 1 s.1-s.2 form; generated, not interpreted)", ""]
    for r in cr.to_dict("records"):
        p, lv = r["cid"].split("=")
        what = f"{r['target']} {MODE_WORD[r['mode']]} MAE"
        tail = f"by {f(r['delta_mae'])} mmHg [{f(r['delta_lo'])}, {f(r['delta_hi'])}] ({r['id']}: {cat.get(r['id'], 'descriptive')})"
        if p == "snr_db":
            s = snr[snr.level == float(lv)].iloc[0]
            L.append(f"- white noise added at SNR_added = {float(lv):g} dB relative to the subject's clean broadband AC RMS "
                     f"(in-band pulsatile SNR ~ {s.inband_snr_db_median:.1f} dB, median over {int(s.n_subjects)} subjects) "
                     f"changed {what} {tail}")
        elif p == "bits":
            L.append(f"- additional relative quantisation to {float(lv):g} bits over the subject's clean range changed {what} {tail}")
    L += ["", "Never state an SNR_added value as an in-band requirement; no ADC bit-depth requirement follows from the "
              "bit-depth results (v2.0 NOISE_DEFINITION, QUANTIZATION_DEFINITION).", ""]
    return "\n".join(L)


def run(a):
    import pandas as pd
    import yaml
    R2 = load_pinned(os.path.join(a.p2exec_dir, "p2_reporting.py"), "p2_reporting_pinned", PINS["p2_reporting.py"])
    V = R2.load_v(a.p2screen_dir)
    if sha_file(a.protocol) != PINS["protocol"]:
        raise Refused("protocol hash differs")
    P = yaml.safe_load(open(a.protocol, encoding="utf-8"))
    asm, an = os.path.realpath(a.assembled), os.path.realpath(a.analysis)
    for d, key in ((asm, "assembled_manifest"), (an, "analysis_manifest")):
        if not R2.verified(V, d) or sha_file(os.path.join(d, "run_manifest.json")) != PINS[key]:
            raise Refused(f"{os.path.basename(d)} does not verify or is not the signed Stage-3B result")
    am = json.load(open(os.path.join(asm, "run_manifest.json")))
    nm = json.load(open(os.path.join(an, "run_manifest.json")))
    if am.get("selected_cohort_sha256") != PINS["selected_cohort"] or am.get("n_subjects") != N_TARGET \
            or nm.get("assembled_manifest_sha256") != PINS["assembled_manifest"]:
        raise Refused("analysis folder is not the analysis of this assembled cohort")
    noise_ref = am["study_effective"]["study1"]["afe"].get("noise_reference", "subject")
    if noise_ref != "subject":
        raise Refused(f"noise_reference is {noise_ref!r}; the in-band SNR table applies to 'subject' only")
    rr = R2.pkg_import(a.pkg_root, "pulsedb_afe.analysis.reading_report", RR_FILES)
    ref = pd.read_csv(os.path.join(asm, "subject_reference.csv"))
    if len(ref) != N_TARGET or ref.subject.nunique() != N_TARGET or not ((ref.ac_rms_inband > 0) & (ref.ac_rms_broadband > 0)).all():
        raise Refused(f"subject_reference.csv does not hold {N_TARGET} valid subject references")
    macro = pd.read_csv(os.path.join(an, "summary_macro.csv"))
    levels = sorted({float(x) for x in macro[macro.param == "snr_db"].level.unique()}, reverse=True)
    want = sorted({float(c["cid"].split("=")[1]) for c in P["conditions"] if c["cid"].startswith("snr_db=")}, reverse=True)
    if levels != want:
        raise Refused("SNR levels in the analysis differ from the protocol")
    snr = pd.DataFrame(rr.inband_snr_table(ref, levels))
    cr = cells_reading(macro, cells_from_protocol(P))
    hyp = pd.read_csv(os.path.join(an, "hypotheses.csv"))
    e0 = R2.e0_gate(json.load(open(os.path.join(an, "e0_diagnostics.json"))))
    e0["phase2_reference_addendum1"] = PHASE2_E0
    md = wording(cr, snr, hyp)
    out = R2.new_dir(a.out_root, "p3_reporting")
    for name, df in (("inband_snr.csv", snr), ("cells_reading.csv", cr)):
        with open(os.path.join(out, name), "x", newline="") as f:
            df.to_csv(f, index=False)
    with open(os.path.join(out, "e0_gate.json"), "x") as f:
        json.dump(e0, f, indent=2)
    with open(os.path.join(out, "wording.md"), "x") as f:
        f.write(md)
    m = {"version": VERSION, "mode": "reporting", "created_utc": V.utc(), "recordings_opened": 0,
         "assembled_manifest_sha256": PINS["assembled_manifest"], "analysis_manifest_sha256": PINS["analysis_manifest"],
         "protocol_sha256": PINS["protocol"], "p2_reporting_sha256": PINS["p2_reporting.py"], "package_pins": R2.PKG_PINS,
         "tool_sha256": sha_file(os.path.abspath(__file__)), "noise_reference": noise_ref,
         "inband_band_hz": [0.5, 8.0], "inband_fs_hz": 125.0, "outcome": "WRITTEN", "exit_code": 0}
    V.finalize(out, m)
    pd.set_option("display.width", 220)
    print(f"In-band pulsatile SNR (median [IQR] over {N_TARGET} subjects):")
    print(snr.round(2).to_string(index=False))
    print("\nReading at the 16 pre-specified cells (each in its own mode; descriptive flags, no cut-off, no category changed):")
    print(cr[["id", "target", "cid", "mode", "delta_mae", "delta_centered", "dcentered_hi", "delta_pearson", "dpearson_hi",
              "bias_change", "pred_std_rel_change", "reading_rule", "review_flags"]].round(3).to_string(index=False))
    print("\nE0 gate:", json.dumps({t: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e0[t].items()} for t in ("SBP", "DBP")}, indent=1))
    print("\n" + md)
    print("Run folder:", out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--assembled", "--analysis", "--protocol", "--pkg-root", "--p2exec-dir", "--p2screen-dir", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        return run(a)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
