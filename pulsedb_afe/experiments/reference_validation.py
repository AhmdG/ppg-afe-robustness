"""Delivery A acceptance run.

Full run (all 43,733 eligible segments) asserts:
  SBP/DBP MAE (stored PPG_F) = 12.522932875555194 / 7.988556453589782 mmHg
  Check B  max|recon - saved e0|  < 0.025 mmHg (historical 0.01945 / 0.01723)
  Check A  (i)  identity VirtualAFE path == reference path (bit-identical input, 0 mmHg)
           (ii) checkpoint on stored PPG_F vs saved e0 < 1e-3 mmHg (historical 2.4e-4 / 1.7e-4)
  per-segment waveform RMSE (recon vs stored PPG_F) < 1e-3; stored bridge < 1e-15
  n_segments == 43733, n_subjects == 144, no silently skipped segments.
With --max-subjects N the full-set-only checks (MAE, counts) are reported but not enforced.
Every threshold comes from the YAML.
"""
from __future__ import annotations
import argparse, json, os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pulsedb_afe.afe.virtual_afe import AFEConfig, VirtualAFE
from pulsedb_afe.processing.digital_filter import make_bandpass_sos
from pulsedb_afe.processing.minmax import minmax
from pulsedb_afe.processing.pipeline import PipelineParams, build_context, reconstruct

VERIFICATION_COLS = ["subset_row_0based", "pass", "raw_filter_normalize_rmse"]


def build_eligible(manifest_path, verification_path, wave_rmse_threshold):
    manifest = pd.read_csv(manifest_path)
    verification = pd.read_csv(verification_path)
    missing = [c for c in VERIFICATION_COLS if c not in verification.columns]
    if missing:
        raise ValueError(f"verification CSV missing columns: {missing}")
    if "stored_filter_normalize_rmse" in verification.columns:
        bad = int((verification["stored_filter_normalize_rmse"] > 1e-14).sum())
        if bad:
            print(f"WARNING: {bad} rows have stored_filter_normalize_rmse > 1e-14")
    has_ctx_cols = {"context_left", "context_right"}.issubset(verification.columns)
    n_both = int(((verification["context_left"] >= 1) & (verification["context_right"] >= 1)).sum()) if has_ctx_cols else -1
    merged = manifest[manifest["has_both_context"].eq(1)].merge(
        verification[VERIFICATION_COLS], on="subset_row_0based", how="inner", validate="one_to_one")
    after_pass = merged[merged["pass"].eq(1)]
    after_rmse = after_pass[after_pass["raw_filter_normalize_rmse"].le(wave_rmse_threshold)]
    diag = {
        "manifest_rows": int(len(manifest)),
        "manifest_has_both_context": int(manifest["has_both_context"].eq(1).sum()),
        "verification_rows": int(len(verification)),
        "verification_context_both_ge1": n_both,
        "merged": int(len(merged)),
        "after_pass_eq_1": int(len(after_pass)),
        "after_raw_filter_normalize_rmse_le_threshold": int(len(after_rmse)),
    }
    return after_rmse, diag


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "reference.yaml")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="root of PulseDB assets (default: $PULSEDB_DIR or dataset.data_dir or '.')")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/reference"))
    ap.add_argument("--max-subjects", type=int, default=0)
    ap.add_argument("--allow-hash-mismatch", action="store_true",
                    help="do not abort when a checkpoint SHA256 differs from Specification v2.0 (documented deviation only)")
    ap.add_argument("--use-original", action="store_true",
                    help="use PulseDB_v2_raw_to_model_validation (must be importable) instead of the port")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config))
    ds, pp, cx, reg, rt = cfg["dataset"], cfg["preprocessing"], cfg["context"], cfg["identity_regression"], cfg["runtime"]
    root = Path(a.data_dir or os.environ.get("PULSEDB_DIR") or ds.get("data_dir") or ".")
    full_run = a.max_subjects == 0

    # torch is imported here so the rest of the package stays importable without it
    import torch
    from pulsedb_afe.models.checkpoint_loader import load_frozen, sha256
    from pulsedb_afe.models.predict import predict
    from pulsedb_afe.models.runtime import configure_runtime, resolve_device
    configure_runtime(rt["seed"], rt["num_cpu_threads"])
    device = resolve_device(rt["device"])
    batch = int(rt["batch_size"])

    if a.use_original:
        from PulseDB_v2_raw_to_model_validation import SubjectMat, add_context     # fail loudly if absent
        origin, add_ctx = "PulseDB_v2_raw_to_model_validation", add_context
    else:
        from pulsedb_afe.data.subject_mat import SubjectMat
        origin, add_ctx = "pulsedb_afe (port)", None

    params = PipelineParams(fs=pp["fs"], win=pp["segment_length"], flank=cx["segments_per_side"],
                            tol_factor=cx["timestamp_tol_factor"], min_left=cx["require_nl_ge"],
                            min_right=cx["require_nr_ge"], minmax_eps=pp["minmax_degenerate_threshold"])
    flt = pp["filter"]
    sos = make_bandpass_sos(pp["fs"], flt["order"], flt["stopband_db"], flt["band_hz"])
    identity_afe = VirtualAFE(AFEConfig(fs_nominal=pp["fs"]))
    assert identity_afe.is_identity
    wave_thr = float(pp["wave_rmse_threshold"])

    a.out_dir.mkdir(parents=True, exist_ok=True)
    eligible, diag = build_eligible(root / ds["manifest_csv"], root / ds["verification_csv"], wave_thr)
    print("=== eligibility diagnostics ===")
    for k, v in diag.items():
        print(f"  {k}: {v}")

    seg_dir, outputs = root / ds["segments_dir"], root / ds["outputs_dir"]
    e0 = pd.read_csv(outputs / "e0_predictions.csv").set_index("record_index")

    from pulsedb_afe.models.identity import expected_hashes, verify_hashes
    fingerprints, models = {}, {}
    for t in ("SBP", "DBP"):
        fingerprints[t] = sha256(outputs / f"pulsedb_ppgonly_resnet18_{t.lower()}.pt")
    model_identity = verify_hashes(fingerprints, expected_hashes(cfg), enforce=not a.allow_hash_mismatch)
    for t in ("SBP", "DBP"):
        models[t] = load_frozen(t, outputs / f"pulsedb_ppgonly_resnet18_{t.lower()}.pt", device)

    files = sorted(eligible.subject_filename.unique())
    if a.max_subjects:
        files = files[:a.max_subjects]

    skips, rows = Counter(), []
    for fname in files:
        recs = eligible[eligible.subject_filename.eq(fname)]
        stored_b, recon_b, afe_b, metas = [], [], [], []
        with SubjectMat(seg_dir / fname, max_cache=256) as mat:
            for r in recs.itertuples(index=False):
                idx, row = int(r.segment_index_python_0based), int(r.subset_row_0based)
                if row not in e0.index:
                    skips["missing_in_e0"] += 1; continue
                built = build_context(mat, idx, params, add_ctx)
                if built is None:
                    skips["context_nl_nr_below_min"] += 1; continue
                ctx, sl, nl, nr = built
                gt = mat.get(idx, "PPG_F")
                recon = reconstruct(ctx, sl, sos, params)
                if recon is None:
                    skips["degenerate_or_nonfinite_window"] += 1; continue
                if len(recon) != params.win or len(gt) != params.win:
                    skips["bad_length"] += 1; continue
                # Check A (i): identity VirtualAFE on the whole context -> same model input
                recon_afe = reconstruct(ctx, sl, sos, params, afe=identity_afe)
                ctx_afe = identity_afe.process_context(ctx, sl)
                bridge = minmax(mat.get(idx, "PPG_Record_F"), eps=params.minmax_eps)
                stored_b.append(gt.astype(np.float32)); recon_b.append(recon.astype(np.float32))
                afe_b.append(recon_afe.astype(np.float32))
                metas.append({"record_index": row, "subject": str(r.Subj_Name), "segment_index": idx,
                              "n_left": nl, "n_right": nr,
                              "wave_rmse": _rmse(recon, gt),
                              "bridge_rmse": _rmse(bridge, gt) if bridge is not None else float("nan"),
                              "afe_identity_equal": bool(np.array_equal(ctx_afe, ctx) and np.array_equal(recon_afe, recon)),
                              "SBP_true": float(e0.loc[row, "SBP_true"]), "DBP_true": float(e0.loc[row, "DBP_true"]),
                              "SBP_saved": float(e0.loc[row, "SBP_pred"]), "DBP_saved": float(e0.loc[row, "DBP_pred"])})
        if not metas:
            continue
        stored_arr, recon_arr, afe_arr = map(np.stack, (stored_b, recon_b, afe_b))
        for t in ("SBP", "DBP"):
            p_s = predict(models[t], stored_arr, batch, device)
            p_r = predict(models[t], recon_arr, batch, device)
            p_a = predict(models[t], afe_arr, batch, device)
            for i, m in enumerate(metas):
                m[f"{t}_stored"], m[f"{t}_recon"], m[f"{t}_afe_identity"] = float(p_s[i]), float(p_r[i]), float(p_a[i])
        rows.extend(metas)

    df = pd.DataFrame(rows).sort_values("record_index")
    df.to_csv(a.out_dir / "reference_segments.csv", index=False)

    summary = {"origin": origin, "full_run": full_run, "n_segments": int(len(df)),
               "n_subjects": int(df.subject.nunique()), "fingerprints": fingerprints, "model_identity": model_identity,
               "eligibility_diagnostics": diag, "skipped": dict(skips), "device": str(device),
               "wave_rmse_max": float(df.wave_rmse.max()), "bridge_rmse_max": float(np.nanmax(df.bridge_rmse)),
               "afe_identity_all_equal": bool(df.afe_identity_equal.all())}
    for t in ("SBP", "DBP"):
        summary[t] = {
            "mae_stored": float(np.mean(np.abs(df[f"{t}_stored"] - df[f"{t}_true"]))),
            "mae_recon": float(np.mean(np.abs(df[f"{t}_recon"] - df[f"{t}_true"]))),
            "checkB_max_abs_mmHg": float(np.max(np.abs(df[f"{t}_recon"] - df[f"{t}_saved"]))),
            "checkA_max_abs_mmHg": float(np.max(np.abs(df[f"{t}_afe_identity"] - df[f"{t}_recon"]))),
            "checkA_checkpoint_vs_saved_max_abs_mmHg": float(np.max(np.abs(df[f"{t}_stored"] - df[f"{t}_saved"]))),
        }
    s, d = summary["SBP"], summary["DBP"]
    checks = {   # always enforced
        "checkA_identity_sbp_ok": s["checkA_max_abs_mmHg"] < reg["checkA_sbp_max_delta_mmHg"],
        "checkA_identity_dbp_ok": d["checkA_max_abs_mmHg"] < reg["checkA_dbp_max_delta_mmHg"],
        "checkA_checkpoint_sbp_ok": s["checkA_checkpoint_vs_saved_max_abs_mmHg"] < reg["checkA_sbp_max_delta_mmHg"],
        "checkA_checkpoint_dbp_ok": d["checkA_checkpoint_vs_saved_max_abs_mmHg"] < reg["checkA_dbp_max_delta_mmHg"],
        "checkB_sbp_ok": s["checkB_max_abs_mmHg"] < reg["checkB_threshold_mmHg"],
        "checkB_dbp_ok": d["checkB_max_abs_mmHg"] < reg["checkB_threshold_mmHg"],
        "wave_rmse_ok": summary["wave_rmse_max"] < wave_thr,
        "stored_bridge_ok": summary["bridge_rmse_max"] < float(pp["stored_bridge_tol"]),
        "afe_identity_bit_identical": summary["afe_identity_all_equal"],
        "no_silent_skips": sum(skips.values()) == 0,
        "eligible_internally_consistent": len(df) + sum(skips.values()) == sum(
            len(eligible[eligible.subject_filename.eq(f)]) for f in files),
    }
    if full_run:   # only meaningful on the full 43,733-segment set
        tol, rtol = reg["baseline_mae_tolerance_mmHg"], reg["recon_mae_tolerance_mmHg"]
        checks.update({
            "sbp_mae_ok": abs(s["mae_stored"] - reg["sbp_baseline_mae_mmHg"]) < tol,
            "dbp_mae_ok": abs(d["mae_stored"] - reg["dbp_baseline_mae_mmHg"]) < tol,
            "sbp_mae_recon_ok": abs(s["mae_recon"] - reg["sbp_baseline_mae_mmHg"]) < rtol,
            "dbp_mae_recon_ok": abs(d["mae_recon"] - reg["dbp_baseline_mae_mmHg"]) < rtol,
            "n_segments_ok": len(df) == ds["n_eligible_segments"],
            "n_subjects_ok": summary["n_subjects"] == ds["n_subjects"],
            "eligible_count_ok": len(eligible) == ds["n_eligible_segments"],
            "verification_context_both_ge1_ok": diag["verification_context_both_ge1"] in (-1, ds["n_eligible_segments"]),
        })
    summary["checks"] = {k: bool(v) for k, v in checks.items()}
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if all(summary["checks"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
