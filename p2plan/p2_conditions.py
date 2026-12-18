"""P2 condition plan (v1): the Phase-2 condition set derived from the specification file, cross-checked with study.yaml."""
import ast, math

PARAMS = ("lpf_hz", "hpf_hz", "snr_db", "fs_hz", "bits", "clip_rel")
SPEC_NAMES = {"lpf_hz": "lpf_hz_grid", "hpf_hz": "hpf_hz_grid", "snr_db": "added_snr_db_grid", "fs_hz": "acquisition_fs_hz_grid",
              "bits": "quantizer_bits_grid", "clip_rel": "clip_level_rel_grid"}
WANT = list(SPEC_NAMES.values()) + ["noise_repetitions", "secondary", "bootstrap_repetitions", "bootstrap_seed", "thresholds_mmHg",
        "modes_primary", "mode_exploratory", "calibration_segments_per_subject", "max_query_segments_per_subject", "query_selection",
        "acquisition_fs_hz_extension", "headline_mode"]


def spec_constants(spec_path):
    tree = ast.parse(open(spec_path, encoding="utf-8").read()); out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) in WANT and n.value is not None:
            try:
                out[n.target.id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    missing = [w for w in WANT if w not in out]
    if missing:
        raise ValueError(f"specification constants not found: {missing}")
    return out


def conditions(c):
    reps = int(c["noise_repetitions"])
    out = [{"cid": "clean", "param": "clean", "level": None, "realizations": 1}]
    for p in PARAMS:
        for lv in c[SPEC_NAMES[p]]:
            out.append({"cid": f"{p}={lv:g}", "param": p, "level": lv, "realizations": reps if p == "snr_db" else 1})
    return out


def plan(spec_path, study_grids, windows_per_subject=52, models=2, n_subjects=458):
    c = spec_constants(spec_path); conds = conditions(c)
    mismatches = {p: [list(c[SPEC_NAMES[p]]), list(study_grids[p])] for p in PARAMS if [float(x) for x in c[SPEC_NAMES[p]]] != [float(x) for x in study_grids[p]]}
    real = sum(x["realizations"] for x in conds)
    return {"n_conditions": len(conds), "n_non_clean": len(conds) - 1, "grid_sizes": {p: len(c[SPEC_NAMES[p]]) for p in PARAMS},
            "realizations_per_window": real, "forward_passes_per_subject": real * windows_per_subject * models,
            "forward_passes_total_at_N": real * windows_per_subject * models * n_subjects, "study_yaml_grid_mismatches": mismatches,
            "excluded_extension_grid_fs_hz": list(c["acquisition_fs_hz_extension"]), "modes_primary": list(c["modes_primary"]),
            "mode_exploratory": c["mode_exploratory"], "headline_mode": c["headline_mode"], "secondary_metrics": list(c["secondary"]),
            "bootstrap": {"repetitions": c["bootstrap_repetitions"], "seed": c["bootstrap_seed"]}, "thresholds_mmHg": list(c["thresholds_mmHg"]),
            "calibration": {"segments": c["calibration_segments_per_subject"], "max_queries": c["max_query_segments_per_subject"], "selection": c["query_selection"]},
            "conditions": conds}
