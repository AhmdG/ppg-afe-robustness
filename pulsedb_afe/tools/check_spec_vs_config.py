"""Machine check of Specification v2.0 against the package configuration and code (torch-free).

    python -m pulsedb_afe.tools.check_spec_vs_config [--study STUDY.yaml] [--config reference.yaml]
                                                     [--subjects-from RUN_DIR] [--json out.json] [--strict]

Statuses:  PASS | FAIL | DEVIATION (known, documented difference) | OPEN (G0 item not yet recorded) | INFO
(--strict turns DEVIATION and OPEN into failures)
Exit code: 0 = no FAIL (and no DEVIATION with --strict), 1 otherwise.
A study file that declares `specification.sensitivity.id` is checked against the spec PLUS exactly the overrides
registered for that S1..S6 - any other difference is a FAIL.
"""
from __future__ import annotations
import argparse, copy, importlib.util, inspect, json, sys, zlib
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, cheby2

from ..provenance import effective_settings, sha256_file, subject_seed_id
from ..experiments.sensitivity import SENSITIVITIES, build_sensitivity_study

CFG = Path(__file__).resolve().parents[1] / "config"
EMBEDDED_SPEC = Path(__file__).resolve().parents[1] / "spec" / "afe_bp_specification_v2_0.py"
SPEC_V2_0_SHA256 = "367e509725f84e3136f2cb9b44e9a7b71c29716205284f747cc2d4d0dee3eac8"   # handoff 2026-10-29


def load_spec(path: Path):
    s = importlib.util.spec_from_file_location("afe_bp_specification_v2_0_loaded", path)
    m = importlib.util.module_from_spec(s)
    sys.modules[s.name] = m
    s.loader.exec_module(m)
    return m


def expected_study(spec, e2b: bool = False) -> dict:
    V, C, M = spec.VIRTUAL_AFE, spec.CALIBRATION, spec.METRICS
    fs = list(V.acquisition_fs_hz_extension if e2b else V.acquisition_fs_hz_grid)
    return {
        "grids": {"lpf_hz": list(V.lpf_hz_grid), "hpf_hz": list(V.hpf_hz_grid), "snr_db": list(V.added_snr_db_grid),
                  "fs_hz": fs, "bits": list(V.quantizer_bits_grid), "clip_rel": list(V.clip_level_rel_grid)},
        "afe": {"filter_order": V.filter_order, "noise_repetitions": V.noise_repetitions,
                "random_seed_base": V.random_seed_base, "noise_reference": V.noise_reference,
                "ref_peak_pct": V.ref_peak_pct, "ref_range_pct": list(V.ref_range_pct), "seed_mode": "spec_literal"},
        "calibration": {"segments_per_subject": C.calibration_segments_per_subject,
                        "max_query_segments_per_subject": C.max_query_segments_per_subject,
                        "query_selection": C.query_selection, "min_query_segments": C.min_query_segments,
                        "representative_calibration": True},
        "eligibility": {"min_eligible_segments_per_subject": 0},
        "metrics": {"bootstrap_repetitions": M.bootstrap_repetitions, "bootstrap_seed": M.bootstrap_seed,
                    "degradation_thresholds_mmHg": list(M.thresholds_mmHg)},
    }


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, status, expected=None, actual=None, note=""):
        self.rows.append(dict(check=name, status=status, expected=expected, actual=actual, note=note))

    def eq(self, name, expected, actual, note="", tol=0.0):
        try:
            ok = bool(np.allclose(np.asarray(expected, float), np.asarray(actual, float), rtol=0, atol=tol)) \
                if not isinstance(expected, (str, bool, type(None))) else expected == actual
            if isinstance(expected, (list, tuple)) and np.shape(expected) != np.shape(actual):
                ok = False
        except (TypeError, ValueError):
            ok = expected == actual
        self.add(name, "PASS" if ok else "FAIL", expected, actual, note)

    @property
    def n(self):
        from collections import Counter
        return Counter(r["status"] for r in self.rows)


def check_settings(rep: Report, study: dict, spec, e2b: bool):
    exp = expected_study(spec, e2b)
    if str((study.get("specification") or {}).get("phase", "")).startswith("exp1"):
        exp["grids"]["fs_hz"] = [20.0]                               # Experiment 1: the single degraded condition
        exp["metrics"]["bootstrap_repetitions"], exp["metrics"]["bootstrap_seed"] = 10000, 20261102   # frozen Experiment-1 protocol
        exp["afe"]["seed_mode"] = "spec_literal"
    sens = (study.get("specification") or {}).get("sensitivity")
    if sens:
        sid = sens["id"]
        if sid not in SENSITIVITIES:
            rep.add("sensitivity id", "FAIL", list(SENSITIVITIES), sid)
        else:
            exp = build_sensitivity_study(exp, sid)
            rep.add("study is sensitivity", "INFO", None, f"{sid} {SENSITIVITIES[sid][0]}",
                    "expected = spec + registry overrides only")
    e, a = effective_settings(exp), effective_settings(study)
    for sec in ("grids", "afe", "calibration", "eligibility", "metrics"):
        for k in sorted(set(e[sec]) | set(a[sec])):
            name = f"{sec}.{k}"
            if name == "afe.seed_mode":
                continue
            rep.eq(name, e[sec].get(k, "<absent>"), a[sec].get(k, "<absent>"))
    sm = a["afe"]["seed_mode"]
    if sm == "spec_literal":
        rep.add("afe.seed_mode", "PASS", "spec_literal", sm)
    else:
        rep.add("afe.seed_mode", "DEVIATION", "spec_literal", sm,
                "noise subject seed = crc32 & 0x7FFFFFFF (all runs <= v0.3.3); streams differ from the spec text for "
                "subjects with crc32 >= 2**31; statistically equivalent; set afe.seed_mode: spec_literal for new runs")
    spec_v = str((study.get("specification") or {}).get("version"))
    rep.eq("study.specification.version", "2.0", spec_v)
    itp = study.get("interpretation") or {}
    if itp:
        rep.eq("interpretation.headline_mode", "cf", itp.get("headline_mode"), "spec: calibration_free")
        rep.eq("interpretation.headline_rule", "conservative", itp.get("headline_rule"))
        rep.eq("interpretation.headline_threshold_in_thresholds", True, 1.0 in a["metrics"]["degradation_thresholds_mmHg"])


def check_reference(rep: Report, cfg: dict, spec):
    D, M, P, C = spec.DATA, spec.MODEL, spec.PREPROC, spec.CALIBRATION
    ds, pp, cx, reg = cfg["dataset"], cfg["preprocessing"], cfg["context"], cfg["identity_regression"]
    rec = cfg.get("model_record") or {}
    rep.eq("reference.specification.version", "2.0", str((cfg.get("specification") or {}).get("version")))
    rep.eq("dataset.name", D.dataset_name, ds["name"])
    rep.eq("dataset.n_subjects", D.expected_n_subjects, ds["n_subjects"])
    rep.eq("dataset.n_eligible_segments", D.expected_n_segments, ds["n_eligible_segments"])
    rep.eq("preprocessing.fs", P.fs_hz, pp["fs"]); rep.eq("preprocessing.segment_length", D.segment_samples, pp["segment_length"])
    rep.eq("preprocessing.filter.order", P.filter_order, pp["filter"]["order"])
    rep.eq("preprocessing.filter.stopband_db", P.stopband_db, pp["filter"]["stopband_db"])
    rep.eq("preprocessing.filter.band_hz", list(P.band_hz), pp["filter"]["band_hz"])
    rep.eq("preprocessing.filter.zero_phase", P.zero_phase, pp["filter"]["zero_phase"])
    rep.eq("preprocessing.minmax_degenerate_threshold", P.minmax_eps, pp["minmax_degenerate_threshold"])
    rep.eq("preprocessing.wave_rmse_threshold", P.wave_rmse_threshold, pp["wave_rmse_threshold"])
    rep.eq("preprocessing.stored_bridge_tol", P.stored_bridge_tol, pp["stored_bridge_tol"])
    rep.eq("context.segments_per_side", D.context_flank_segments, cx["segments_per_side"])
    rep.eq("context.require_nl_ge", D.context_min_left, cx["require_nl_ge"])
    rep.eq("context.require_nr_ge", D.context_min_right, cx["require_nr_ge"])
    rep.eq("context.timestamp_tol_factor", D.timestamp_tol_factor, cx["timestamp_tol_factor"])
    rep.eq("identity_regression.sbp_baseline_mae", P.baseline_mae_sbp_mmHg, reg["sbp_baseline_mae_mmHg"])
    rep.eq("identity_regression.dbp_baseline_mae", P.baseline_mae_dbp_mmHg, reg["dbp_baseline_mae_mmHg"])
    rep.eq("identity_regression.baseline_mae_tolerance", P.baseline_mae_tolerance_mmHg, reg["baseline_mae_tolerance_mmHg"])
    rep.eq("identity_regression.checkB_threshold", P.check_b_threshold_mmHg, reg["checkB_threshold_mmHg"])
    rep.eq("model_record.sha256_sbp", M.sha256_sbp, str(rec.get("sha256_sbp", "")).lower(), "ENFORCED at run time by sweep / reference_validation")
    rep.eq("model_record.sha256_dbp", M.sha256_dbp, str(rec.get("sha256_dbp", "")).lower(), "ENFORCED at run time")
    rep.eq("model_record.expected_parameters_per_network", M.n_parameters_per_network, rec.get("expected_parameters_per_network"))
    rep.eq("model_record.input_channels", M.input_channels, rec.get("input_channels"))
    rep.eq("model_record.weights_frozen", M.weights_frozen, rec.get("weights_frozen"))
    rep.eq("model_record.finetuning_allowed", M.allow_finetuning, rec.get("finetuning_allowed"))
    lin = cfg.get("lineage_record") or {}
    rep.eq("lineage.train_file", D.train_file, lin.get("train_file")); rep.eq("lineage.test_file", D.test_file, lin.get("test_file"))
    rel = lin.get("relation_to_calfree_test_subset")
    rep.add("lineage.relation_to_calfree_test_subset (G0 item 3)", "INFO" if rel else "OPEN", "all|subset|other", rel,
            "" if rel else "OPEN: run check_subject_overlap and record the result (blocking for generalisation claims)")


def check_code(rep: Report, spec):
    """Facts about the implementation that the spec states in prose."""
    from ..afe.noise import add_white_gaussian_ctx, segment_rng
    from ..afe.quantization import quantize
    from ..afe.sampling import anti_alias_sos, simulate_sampling
    from ..afe.virtual_afe import AFEConfig
    from ..processing.digital_filter import make_bandpass_sos
    V, P = spec.VIRTUAL_AFE, spec.PREPROC
    # digital band-pass == cheby2(4, 20, [0.5, 8]) sos
    exp = cheby2(P.filter_order, P.stopband_db, list(P.band_hz), btype="bandpass", fs=P.fs_hz, output="sos")
    rep.eq("code: digital band-pass sos", True, bool(np.allclose(make_bandpass_sos(P.fs_hz), exp, atol=1e-12)))
    # anti-alias
    rep.eq("code: anti-alias order default", V.anti_alias_order, inspect.signature(simulate_sampling).parameters["aa_order"].default)
    ref = butter(V.anti_alias_order, V.anti_alias_fc_ratio * 25.0, btype="low", fs=125.0, output="sos")
    rep.eq("code: anti-alias fc = 0.45*fs_target", True, bool(np.allclose(anti_alias_sos(25.0, 125.0), ref, atol=1e-12)))
    rep.eq("code: fs_target > fs_nominal rejected", True, _raises(lambda: simulate_sampling(np.zeros(100), 200.0, 125.0)))
    # quantiser: exactly 2^N levels, saturating
    x = np.linspace(-1.5, 1.5, 20001)
    q = quantize(x, 4, 2.0, 0.0)
    rep.eq("code: N-bit quantiser has 2^N levels", 16, int(len(np.unique(q))))
    rep.eq("code: quantiser saturates at [-V/2, V/2 - step]", True, bool(np.isclose(q.min(), -1.0) and np.isclose(q.max(), 1.0 - 2.0 / 16)))
    # analog filter order default (spec: first order)
    rep.eq("code: AFEConfig.analog_order default", V.filter_order, AFEConfig().analog_order)
    # noise: SeedSequence([base+rep, crc32, seg]) under spec_literal; centre drawn first
    name, base, rep_i, seg = "p999968", V.random_seed_base, 3, 17
    lit = np.random.default_rng(np.random.SeedSequence([base + rep_i, zlib.crc32(name.encode()), seg])).normal(size=4)
    got = segment_rng(base + rep_i, subject_seed_id(name, "spec_literal"), seg).normal(size=4)
    rep.eq("code: noise stream (spec_literal) == spec SeedSequence formula", True, bool(np.array_equal(lit, got)))
    a = add_white_gaussian_ctx(np.zeros(3750), slice(1250, 2500), 1.0, segment_rng(1, 2, 3))[1250:2500]
    b = add_white_gaussian_ctx(np.zeros(1250), slice(0, 1250), 1.0, segment_rng(1, 2, 3))
    rep.eq("code: centre-window noise independent of context length (centre drawn first)", True, bool(np.array_equal(a, b)))


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


def check_conditions(rep: Report, study: dict, spec):
    from ..experiments.design import build_conditions
    c = build_conditions(study)
    n_exp = 1 + sum(len(study["grids"][p]) for p in ("lpf_hz", "hpf_hz", "snr_db", "fs_hz", "bits", "clip_rel"))
    rep.eq("conditions: count = 1 + sum(grid sizes)", n_exp, len(c))
    if (study.get("specification") or {}).get("phase") == "phase1_exploratory":
        rep.eq("conditions: Phase-1 main grid has 37 conditions", 37, len(c))
    snr = [x.n_reps for x in c if x.param == "snr_db"]
    rep.eq("conditions: noise realisations per SNR level", [study["afe"]["noise_repetitions"]] * len(snr), snr)


def check_seed_impact(rep: Report, run_dir: Path):
    import pandas as pd
    p = run_dir / "per_subject_metrics.csv"
    if not p.exists():
        rep.add("seed impact", "INFO", None, "per_subject_metrics.csv not found", str(run_dir)); return
    subj = sorted(pd.read_csv(p, usecols=["subject"]).subject.unique())
    diff = [s for s in subj if subject_seed_id(s, "legacy_masked") != subject_seed_id(s, "spec_literal")]
    rep.add("seed impact: subjects whose noise stream differs legacy vs spec_literal", "INFO", None,
            f"{len(diff)} of {len(subj)}", "only the snr_db sweep is stochastic; affected subjects: " + ", ".join(diff[:10]) + (" ..." if len(diff) > 10 else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=Path, default=CFG / "study.yaml")
    ap.add_argument("--config", type=Path, default=CFG / "reference.yaml")
    ap.add_argument("--spec", type=Path, default=EMBEDDED_SPEC, help="spec file to check against (default: the embedded copy)")
    ap.add_argument("--subjects-from", type=Path, default=None, help="run dir: report how many subjects the seed deviation touches")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)

    rep = Report()
    sha = sha256_file(a.spec)
    rep.eq("spec file SHA256 (v2.0 handoff 2026-10-29)", SPEC_V2_0_SHA256, sha, str(a.spec))
    spec = load_spec(a.spec)
    study, cfg = yaml.safe_load(open(a.study)), yaml.safe_load(open(a.config))
    e2b = str((study.get("specification") or {}).get("phase", "")).startswith("e2b")
    check_settings(rep, study, spec, e2b)
    check_reference(rep, cfg, spec)
    check_conditions(rep, study, spec)
    check_code(rep, spec)
    if a.subjects_from:
        check_seed_impact(rep, a.subjects_from)

    w = max(len(r["check"]) for r in rep.rows)
    for r in rep.rows:
        extra = "" if r["status"] == "PASS" else f"  expected={r['expected']!r} actual={r['actual']!r}  {r['note']}"
        print(f"{r['status']:9s} {r['check']:<{w}s}{extra}")
    n = rep.n
    print(f"\n{n['PASS']} PASS, {n['FAIL']} FAIL, {n['DEVIATION']} DEVIATION, {n['OPEN']} OPEN, {n['INFO']} INFO   (study={a.study.name}, spec sha {sha[:12]})")
    if a.json:
        a.json.write_text(json.dumps({"summary": dict(n), "spec_sha256": sha, "study": str(a.study), "checks": rep.rows}, indent=2, default=str))
    return 1 if (n["FAIL"] or (a.strict and (n["DEVIATION"] or n["OPEN"]))) else 0


if __name__ == "__main__":
    raise SystemExit(main())
