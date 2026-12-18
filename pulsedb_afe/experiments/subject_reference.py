"""Per-subject clean-reference table (broadband and 0.5-8 Hz AC RMS, percentiles). Torch-free, no model needed.

Needed to report the IN-BAND pulsatile SNR next to SNR_added for runs made before v0.4.0 (new sweeps write
subject_reference.csv themselves).   python -m pulsedb_afe.experiments.subject_reference --data-dir $PWD --out runs/sweep/subject_reference.csv
"""
from __future__ import annotations
import argparse, os
from pathlib import Path
import pandas as pd
import yaml

from ..afe.reference import SubjectReference
from ..data.subject_mat import SubjectMat
from ..processing.digital_filter import make_bandpass_sos
from .sweep import REF_COLS, load_eligible_items, reference_row

CFG = Path(__file__).resolve().parents[1] / "config"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, default=CFG / "study.yaml")
    ap.add_argument("--config", type=Path, default=CFG / "reference.yaml")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-subjects", type=int, default=0)
    a = ap.parse_args(argv)
    study, cfg = yaml.safe_load(open(a.study)), yaml.safe_load(open(a.config))
    ds, pp = cfg["dataset"], cfg["preprocessing"]
    root = Path(a.data_dir or os.environ.get("PULSEDB_DIR") or ds.get("data_dir") or ".")
    sos = make_bandpass_sos(pp["fs"], pp["filter"]["order"], pp["filter"]["stopband_db"], pp["filter"]["band_hz"])
    by_file, _ = load_eligible_items(root, ds, pp)
    files = sorted(by_file)[: a.max_subjects or None]
    min_q = int(study["calibration"]["min_query_segments"])
    rows = []
    for f in files:
        name, items = by_file[f]
        if len(items) < 1 + min_q:
            continue
        with SubjectMat(root / ds["segments_dir"] / f, max_cache=256) as mat:
            ws = [mat.get(it["idx"], "PPG_Record") for it in items]
        ref = SubjectReference.from_windows(ws, study["afe"]["ref_peak_pct"], tuple(study["afe"]["ref_range_pct"]))
        rows.append(reference_row(name, ref, ws, sos))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REF_COLS).to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(rows)} subjects)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
