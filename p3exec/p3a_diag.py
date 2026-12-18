#!/usr/bin/env python3
"""P3A-DIAG-01 v1.0 (POST HOC, descriptive): why do the Stage-3A combinations of a high-pass filter with quantisation or
clipping show dMAE of +11 to +17 mmHg? Not part of the frozen analysis; it changes no Stage-3A result.

Question checked: quantisation uses a fixed window [q_lo, q_hi] (the subject's clean raw P0.05-P99.95) and clipping uses
fixed limits mean_level +- level * ac_peak (Specification v2.0), both on the clean signal WITH its DC level. In the
package's stage order the high-pass runs first and removes that level, so the filtered signal sits near 0. If 0 lies
outside the quantiser window or the clip limits, the filtered signal is pinned to one code / one limit.
Reads only the locked Stage-3A assembled and analysis folders (subject_reference.csv, summary_macro.csv,
per_subject_metrics.csv, failed_windows.csv); opens no recording; writes one new folder (diag.json + manifest).
Console output: counts and medians only, never identifiers.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import secrets
import types

VERSION = "p3a_diag/1.0"
PINS = {
    "assembled_manifest": "cf5d54d8cd9fe1589b743cdb4d2ab51e2bdfdaa0a68f70cb8200015a94157c3f",
    "analysis_manifest": "1319041caaec48ce1672f87e6e9b1dab7b4c85fe1c39daafa3bb91073f4c8950",
    "p2_screen_v1_1.py": "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657",
}
HYP = {"SBP": {"hpf": "hpf_hz=0.1", "bits": "bits=5", "clip": "clip_rel=0.8", "clip_level": 0.8},
       "DBP": {"hpf": "hpf_hz=0.25", "bits": "bits=4", "clip": "clip_rel=0.7", "clip_level": 0.7}}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_v(p2screen_dir):
    p = os.path.join(p2screen_dir, "p2_screen_v1_1.py")
    src = open(p, "rb").read()
    if hashlib.sha256(src).hexdigest() != PINS["p2_screen_v1_1.py"]:
        raise SystemExit("REFUSED: p2_screen_v1_1.py differs from its pinned SHA-256")
    m = types.ModuleType("p2_screen_v1_1"); m.__file__ = p; sys.modules["p2_screen_v1_1"] = m
    exec(compile(src, p, "exec"), m.__dict__)
    return m


def med(x):
    import numpy as np
    x = np.asarray(x, float)
    return None if len(x) == 0 else round(float(np.nanmedian(x)), 4)


def main(argv=None):
    import numpy as np
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--assembled", "--analysis", "--p2screen-dir", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    V = load_v(a.p2screen_dir)
    asm, an = os.path.realpath(a.assembled), os.path.realpath(a.analysis)
    for d, key in ((asm, "assembled_manifest"), (an, "analysis_manifest")):
        with contextlib.redirect_stdout(io.StringIO()):
            ok = V.verify(d) == 0
        if not ok or sha_file(os.path.join(d, "run_manifest.json")) != PINS[key]:
            print(f"REFUSED: {os.path.basename(d)} does not verify or is not the locked Stage-3A folder"); return 2
    ref = pd.read_csv(os.path.join(asm, "subject_reference.csv")).set_index("subject")
    macro = pd.read_csv(os.path.join(an, "summary_macro.csv"))
    ps = pd.read_csv(os.path.join(an, "per_subject_metrics.csv"))
    fails = pd.read_csv(os.path.join(an, "failed_windows.csv"))
    zero_out_q = (ref.q_lo > 0) | (ref.q_hi < 0)
    rel = ref.mean_level.abs() / ref.ac_peak
    res = {"n_subjects": int(len(ref)),
           "reference": {"median_mean_level": med(ref.mean_level), "median_ac_peak": med(ref.ac_peak), "median_q_lo": med(ref.q_lo),
                         "median_q_hi": med(ref.q_hi), "median_abs_mean_level_over_ac_peak": med(rel),
                         "subjects_with_0_outside_quantiser_window": int(zero_out_q.sum())},
           "failed_windows_total": int(fails.n_failed.sum()), "targets": {}}
    for t, h in HYP.items():
        zero_out_c = rel > h["clip_level"]
        res["reference"][f"subjects_with_0_outside_clip_limits_at_{h['clip_level']}"] = int(zero_out_c.sum())
        cids = ["clean", h["hpf"], h["bits"], h["clip"], f"{h['hpf']}+{h['bits']}", f"{h['hpf']}+{h['clip']}",
                f"lpf_hz=4+{h['bits']}", f"lpf_hz=4+{h['clip']}", f"{h['bits']}+{h['clip']}"]
        m = macro[(macro["mode"] == "cf") & (macro.target == t)].set_index("cid")
        tab = {c: {"mae": round(float(m.loc[c, "mae"]), 3), "pred_std": round(float(m.loc[c, "pred_std"]), 3),
                   "bias": round(float(m.loc[c, "bias"]), 3)} for c in cids if c in m.index}
        p = ps[(ps["mode"] == "cf") & (ps.target == t)].pivot(index="subject", columns="cid", values="mae")
        split = {}
        for pair, flag in ((f"{h['hpf']}+{h['bits']}", zero_out_q), (f"{h['hpf']}+{h['clip']}", zero_out_c)):
            d = (p[pair] - p["clean"]).reindex(ref.index)
            split[pair] = {"0_outside_window": {"n": int(flag.sum()), "median_dMAE": med(d[flag])},
                           "0_inside_window": {"n": int((~flag).sum()), "median_dMAE": med(d[~flag])}}
        res["targets"][t] = {"macro_cf": tab, "per_subject_dMAE_by_window": split}
    out = os.path.join(os.path.realpath(a.out_root), f"p3a_diag_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "diag.json"), "x") as f:
        json.dump(res, f, indent=2)
    V.finalize(out, {"version": VERSION, "mode": "post_hoc_diagnostic", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                     "recordings_opened": 0, "assembled_manifest_sha256": PINS["assembled_manifest"],
                     "analysis_manifest_sha256": PINS["analysis_manifest"], "tool_sha256": sha_file(os.path.abspath(__file__)),
                     "outcome": "WRITTEN", "exit_code": 0})
    print(json.dumps(res, indent=1))
    print("Run folder:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
