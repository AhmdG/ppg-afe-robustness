#!/usr/bin/env python3
"""Validate PulseDB v2 VitalDB PPG_Record -> PPG_Record_F -> PPG_F.

Reads only a representative, reproducible sample from selected_segments.csv; no model
training, original file modification, internet access, or waveform exports.

Distinguishes:
  A) VERIFIED bridge: stored PPG_Record_F -> per-window min-max -> PPG_F
  B) HYPOTHESIS: raw PPG_Record -> filtered PPG_Record_F
The published filter family (Chebyshev II, 0.5-8 Hz) is tested with a small grid
of plausible settings and filtering contexts. A failure to match exactly DOES
NOT prove the PulseDB reference is wrong: the original processing may have
been performed at a different rate, before extraction, with different padding,
etc.

Installation: pip install numpy scipy h5py matplotlib
Example:
 python PulseDB_v2_raw_to_model_validation.py \
    --segments-dir PulseDB_Vital_selected \
    --selection-csv selected_segments.csv \
    --out-dir PulseDB_raw_to_model_report \
    --per-subject 3 --context-segments 12

Generated files:
  preprocessing_summary.json           main analysis and caveats
  sampled_segment_metrics.csv          one row per sampled subject/segment
  filter_candidate_metrics.csv         one row per candidate x sampled segment
  filter_candidate_ranking.csv         aggregate rank and error distributions
  example_waveforms.png                plotted example (only local)

No clinical-grade, electrical AFE, or subject-independent inference claims.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from collections import defaultdict, OrderedDict
from pathlib import Path
import warnings

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, cheby2, sosfiltfilt, sosfilt

FS_DEFAULT = 125.0


class SubjectMat:
    """Small on-demand reader supporting MATLAB v7.3 reference struct and v7."""
    def __init__(self, path, max_cache=512):
        self.path = Path(path)
        self.h5 = h5py.is_hdf5(str(path))
        self.cache = OrderedDict()
        self.max_cache = max_cache
        self.file = None
        if self.h5:
            self.file = h5py.File(path, "r")
            if "Subj_Wins" not in self.file:
                raise ValueError(f"Subj_Wins missing from {path}")
            self.data = self.file["Subj_Wins"]
            if not isinstance(self.data, h5py.Group):
                raise ValueError("HDF5 Subj_Wins is not a group")
            self.fields = set(self.data.keys())
            self.n = int(np.prod(self.data["PPG_Record"].shape))
        else:
            obj = loadmat(path, struct_as_record=False, squeeze_me=False)
            self.data = np.asarray(obj["Subj_Wins"]).ravel(order="F")
            self.n = len(self.data)
            self.fields = set(self.data[0]._fieldnames) if self.n else set()

    def get(self, index, field):
        key = (index, field)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if field not in self.fields:
            raise KeyError(f"No {field} in {self.path.name}")
        if not (0 <= index < self.n):
            raise IndexError(f"segment index={index} out of bounds (size={self.n})")
        if self.h5:
            ds = self.data[field]
            pos = np.unravel_index(index, ds.shape, order="F")
            el = ds[pos]
            if h5py.check_dtype(ref=ds.dtype) is not None:
                if not el:
                    return np.array([], dtype=np.float64)
                el = self.file[el][()]
        else:
            el = getattr(self.data[index], field)
        ans = np.asarray(el, dtype=np.float64).ravel(order="F")
        self.cache[key] = ans
        if len(self.cache) > self.max_cache:
            self.cache.popitem(last=False)
        return ans

    def close(self):
        if self.file is not None:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def selection_by_file(path):
    files = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = set(reader.fieldnames or [])
        needed = {"subject_filename", "segment_index_python_0based", "Subj_Name", "subset_row_0based"}
        if not needed.issubset(names):
            raise ValueError(f"Missing selection CSV columns: {needed - names}")
        for r in reader:
            ix = int(r["segment_index_python_0based"])
            fname = r["subject_filename"].strip()
            if ix < 0 or not fname.startswith("p") or not fname.endswith(".mat"):
                raise ValueError(f"Invalid selection row: {r}")
            files[fname].append((ix, r["Subj_Name"].strip(), int(r["subset_row_0based"])))
    if not files:
        raise ValueError("No selected segments found")
    return files


def minmax(x):
    arr = np.asarray(x, dtype=np.float64)
    scale = float(np.ptp(arr))
    if not np.isfinite(arr).all() or not scale > 1e-12:
        return None
    return (arr - float(arr.min())) / scale


def stats(estimate, reference, center_frac=0.8):
    if estimate is None or reference is None or len(estimate) != len(reference):
        return {"rmse": None, "center_rmse": None, "corr": None, "center_corr": None, "max_abs": None}
    est = np.asarray(estimate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if not (np.isfinite(est).all() and np.isfinite(ref).all()):
        return {"rmse": None, "center_rmse": None, "corr": None, "center_corr": None, "max_abs": None}
    n = len(ref)
    trim = int(n * (1.0 - center_frac) / 2)
    ec, rc = est[trim:n-trim], ref[trim:n-trim]
    def corr(a,b):
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return None
        return float(np.corrcoef(a,b)[0,1])
    return {"rmse": float(np.sqrt(np.mean((est-ref)**2))),
            "center_rmse": float(np.sqrt(np.mean((ec-rc)**2))),
            "corr": corr(est,ref), "center_corr": corr(ec,rc),
            "max_abs": float(np.max(np.abs(est-ref)))}


def candidate_filters(fs):
    # 'order' is scipy's low-pass-prototype order; bandpass has twice that order.
    # Cheby2 Wn specifies STOPBAND edges, so passband differs.
    specs = []
    for order in (2,4,8):
        for rs in (20,30,40):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sos = cheby2(order, rs=rs, Wn=[0.5,8.0], btype="bandpass", fs=fs, output="sos")
            specs.append((f"cheby2_n{order}_rs{rs}", sos))
    for order in (2,4,8):
        sos = butter(order, [0.5,8.0], btype="bandpass", fs=fs, output="sos")
        specs.append((f"butter_n{order}", sos))
    return specs


def add_context(mat, idx, center_raw, center_t, fs, flank):
    """Use adjacent *original* 10-s segments, but only when timestamps join exactly.

    Do not cross missing/rejected windows or clip resets.  Returns raw array and
    slice identifying original center segment.  If adjacent T is not reliable,
    the center segment alone is used, and context size is reported explicitly.
    """
    left = []
    right = []
    left_t = center_t
    right_t = center_t
    dt = 1.0 / fs
    tol = 0.05 * dt  # timestamps should agree within 0.4ms at 125 Hz
    for offset in range(1, flank+1):
        k = idx-offset
        if k < 0:
            break
        t = mat.get(k, "T")
        x = mat.get(k, "PPG_Record")
        if len(t) != len(x) or len(x) != len(center_raw) or not np.isfinite(t).all():
            break
        if abs((left_t[0] - t[-1]) - dt) > tol:
            break
        left.insert(0, x)
        left_t = t
    for offset in range(1, flank+1):
        k = idx+offset
        if k >= mat.n:
            break
        t = mat.get(k, "T")
        x = mat.get(k, "PPG_Record")
        if len(t) != len(x) or len(x) != len(center_raw) or not np.isfinite(t).all():
            break
        if abs((t[0] - right_t[-1]) - dt) > tol:
            break
        right.append(x)
        right_t = t
    nleft = len(left)
    nright = len(right)
    n = len(center_raw)
    stack = np.concatenate([*left, center_raw, *right])
    return stack, slice(nleft*n,(nleft+1)*n), nleft, nright


def csv_write(path, data):
    if not data:
        return
    fields = list(data[0])
    for row in data[1:]:
        fields.extend(k for k in row if k not in fields)
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(data)


def safe_numbers(obj):
    if isinstance(obj, dict):
        return {k:safe_numbers(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [safe_numbers(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def aggregate(rows, key, name, field):
    vals = np.array([r.get(field) for r in rows if r.get(key) == name and r.get(field) is not None],float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return {"n":0, "median":None,"p90":None,"max":None}
    return {"n":int(len(vals)), "median":float(np.median(vals)),
            "p90":float(np.percentile(vals,90)), "max":float(np.max(vals))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments-dir", required=True, type=Path)
    parser.add_argument("--selection-csv", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("PulseDB_raw_to_model_report"))
    parser.add_argument("--per-subject", type=int, default=3, help="Default 3 from time/index-spread selected segments per subject")
    parser.add_argument("--context-segments", type=int, default=12, help="Use at most N continuous 10-second neighbors on each side")
    parser.add_argument("--max-subjects", type=int, default=0, help="0 = all; use 2 for quick test")
    parser.add_argument("--fs", type=float, default=FS_DEFAULT)
    args = parser.parse_args()
    if not args.segments_dir.is_dir() or not args.selection_csv.is_file():
        parser.error("The subject directory or selected_segments.csv cannot be found")
    if not 0 < args.fs or args.fs <= 16 or args.per_subject < 1 or args.context_segments < 0 or args.max_subjects < 0:
        parser.error("Check sampling rate and nonnegative sampling/context options")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = selection_by_file(args.selection_csv)
    spec = candidate_filters(args.fs)
    files = sorted(selected)
    if args.max_subjects:
        files = files[:args.max_subjects]
    sample_rows = []
    candidate_rows = []
    problems = []
    plot_data = None

    for file_number, filename in enumerate(files,1):
        path = args.segments_dir / filename
        if not path.is_file():
            problems.append({"file":filename,"error":"missing file"})
            print(f"[{file_number}/{len(files)}] MISSING {filename}", flush=True)
            continue
        try:
            with SubjectMat(path) as mat:
                for fld in ("T","PPG_Record","PPG_Record_F","PPG_F"):
                    if fld not in mat.fields:
                        raise ValueError(f"Field {fld} missing")
                # Spread samples through original *segment index*, not randomized subset row.
                chosen = sorted(selected[filename], key=lambda r:r[0])
                chosen_at = np.unique(np.linspace(0,len(chosen)-1, num=min(args.per_subject,len(chosen)), dtype=int))
                for position in chosen_at:
                    idx, subject, subset_row = chosen[int(position)]
                    try:
                        raw = mat.get(idx,"PPG_Record")
                        filt = mat.get(idx,"PPG_Record_F")
                        truth = mat.get(idx,"PPG_F")
                        t = mat.get(idx,"T")
                        if len(raw) != len(filt) or len(raw) != len(truth) or len(t) != len(raw):
                            raise ValueError("Inconsistent sample lengths for raw/filtered/model/T")
                        if len(raw)<200 or not (np.isfinite(raw).all() and np.isfinite(filt).all() and np.isfinite(truth).all()):
                            raise ValueError("Signal empty/short or contains NaN/Inf")
                        mm = minmax(filt)
                        if mm is None:
                            raise ValueError("PPG_Record_F constant or unusable")
                        bridge = stats(mm, truth)
                        # Zero/positive affine-change invariance of *stored filtered* PPG.
                        # This is a mathematical property, not yet an AFE result.
                        gauge = stats(minmax(2*filt+5),truth)
                        base = {"filename":filename,"subject":subject,"subset_row_0based":subset_row,
                                "segment_index_0based":idx,"samples":int(len(raw)),
                                "raw_mean":float(raw.mean()),"raw_p2p":float(np.ptp(raw)),
                                "filtered_mean":float(filt.mean()),"filtered_p2p":float(np.ptp(filt)),
                                "model_min":float(truth.min()),"model_max":float(truth.max()),
                                "stored_minmax_rmse":bridge["rmse"],
                                "stored_minmax_max_abs":bridge["max_abs"],
                                "affine_invariance_rmse":gauge["rmse"],
                                "median_dt_s":float(np.median(np.diff(t))),
                                "timestamp_start_s":float(t[0])}
                        with_context, slice_center, nl,nr = add_context(mat,idx,raw,t,args.fs,args.context_segments)
                        base.update({"neighbors_left":nl,"neighbors_right":nr})
                        sample_rows.append(base)
                        for base_name,sos in spec:
                            for method in ("window_zerophase", "context_zerophase", "context_causal"):
                                if method == "window_zerophase":
                                    yy = sosfiltfilt(sos,raw)
                                elif method == "context_zerophase":
                                    yy = sosfiltfilt(sos,with_context)[slice_center]
                                else:
                                    yy = sosfilt(sos,with_context)[slice_center]
                                yyn = minmax(yy)
                                normalized_score = stats(yyn,truth)
                                # stored filtered amplitude may differ if filtering order differed;
                                # compare relative to std of reference filtered signal.
                                denom = max(float(np.std(filt)),1e-12)
                                rec = {"filename":filename,"subject":subject,
                                       "segment_index_0based":idx, "subset_row_0based":subset_row,
                                       "candidate":base_name+"__"+method,
                                       "filter":base_name,"method":method,
                                       "model_rmse":normalized_score["rmse"],
                                       "model_center_rmse":normalized_score["center_rmse"],
                                       "model_corr":normalized_score["corr"],
                                       "model_center_corr":normalized_score["center_corr"],
                                       "filtered_rmse_over_ref_std":float(np.sqrt(np.mean((yy-filt)**2))/denom),
                                       "neighbors_left":nl,"neighbors_right":nr}
                                candidate_rows.append(rec)
                                # Keep the first example, plus a representative filter candidate.
                                if plot_data is None and base_name=="cheby2_n4_rs20" and method=="context_zerophase":
                                    plot_data = {"raw":raw.copy(),"filtered":filt.copy(),"model":truth.copy(),
                                                 "candidate":yy.copy(),"candidate_model":yyn.copy(),
                                                 "filename":filename,"segment_index":idx,"left":nl,"right":nr}
                    except Exception as err:
                        problems.append({"file":filename,"index":idx,"error":f"{type(err).__name__}: {err}"})
            print(f"[{file_number}/{len(files)}] {filename}: completed, sampled {len(chosen_at)}",flush=True)
        except Exception as err:
            problems.append({"file":filename,"error":f"{type(err).__name__}: {err}"})
            print(f"[{file_number}/{len(files)}] ERROR {filename}: {err}", flush=True)

    ranking = []
    for name,_ in spec:
        for method in ("window_zerophase","context_zerophase","context_causal"):
            full_name = name+"__"+method
            a = aggregate(candidate_rows,"candidate",full_name,"model_rmse")
            b = aggregate(candidate_rows,"candidate",full_name,"model_center_rmse")
            c = aggregate(candidate_rows,"candidate",full_name,"model_center_corr")
            d = aggregate(candidate_rows,"candidate",full_name,"filtered_rmse_over_ref_std")
            ranking.append({"candidate":full_name,"n":a["n"],
                            "median_model_rmse":a["median"],"p90_model_rmse":a["p90"],
                            "median_model_center_rmse":b["median"],
                            "median_model_center_corr":c["median"],
                            "median_filtered_rmse_over_ref_std":d["median"]})
    ranking.sort(key=lambda r: (r["median_model_center_rmse"] is None,
                                r["median_model_center_rmse"] if r["median_model_center_rmse"] is not None else 1e9))
    csv_write(args.out_dir/"sampled_segment_metrics.csv",sample_rows)
    csv_write(args.out_dir/"filter_candidate_metrics.csv",candidate_rows)
    csv_write(args.out_dir/"filter_candidate_ranking.csv",ranking)

    if plot_data is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            eg=plot_data
            tt=np.arange(len(eg["raw"]))/args.fs
            fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
            ax[0].plot(tt,eg["raw"],linewidth=0.9,label="PPG_Record (raw)")
            ax[0].set_ylabel("recorded units");ax[0].legend()
            ax[1].plot(tt,eg["filtered"],linewidth=1.1,label="PPG_Record_F stored")
            ax[1].plot(tt,eg["candidate"],linewidth=0.9,label="candidate cheby2_4_rs20 (context)",alpha=0.7)
            ax[1].set_ylabel("filtered units");ax[1].legend()
            ax[2].plot(tt,eg["model"],linewidth=1.2,label="PPG_F stored")
            ax[2].plot(tt,eg["candidate_model"],linewidth=0.9,label="candidate filtered + minmax",alpha=0.7)
            ax[2].set_ylabel("normalized [0,1]");ax[2].set_xlabel("seconds");ax[2].legend()
            fig.suptitle(f'{eg["filename"]}, segment {eg["segment_index"]}; context left={eg["left"]}, right={eg["right"]}')
            fig.tight_layout()
            fig.savefig(args.out_dir/"example_waveforms.png",dpi=140)
            plt.close(fig)
        except Exception as e:
            problems.append({"plot":"not produced","error":str(e)})

    br_rmse = np.array([r["stored_minmax_rmse"] for r in sample_rows]) if sample_rows else np.array([])
    affine_rmse = np.array([r["affine_invariance_rmse"] for r in sample_rows]) if sample_rows else np.array([])
    n_both = int(sum(r["neighbors_left"]>0 and r["neighbors_right"]>0 for r in sample_rows))
    confident_minmax = bool(len(br_rmse)>0 and float(np.max(br_rmse))<=1e-8)
    report={"study":"PulseDB v2 raw-to-model preprocessing bridge: SIGNAL-DOMAIN only",
            "subjects_requested":len(files),
            "subjects_sampled":len({r['subject'] for r in sample_rows}),
            "segments_sampled":len(sample_rows),
            "stored_filtered_to_model_minmax":{
                "pass_tolerance_1e-8":confident_minmax,
                "median_rmse":float(np.median(br_rmse)) if len(br_rmse) else None,
                "max_rmse":float(np.max(br_rmse)) if len(br_rmse) else None,
                "median_affine_invariance_rmse":float(np.median(affine_rmse)) if len(affine_rmse) else None},
            "filter_hypotheses":{
                "note":"All candidate filters are hypotheses; exact authors' raw-to-filtered pipeline may include resampling before filtering, continuous-record filtering, different initial states, or preprocessing not included here.",
                "sampling_hz":args.fs,
                "context_segments_requested_on_each_side":args.context_segments,
                "sample_segments_with_both_context_neighbors":n_both,
                "candidate_count":len(ranking),
                "best_candidate_by_median_center_rmse":ranking[0] if ranking and ranking[0]["n"] else None,
                "top5_candidates":ranking[:5]},
            "problems_count":len(problems),"problems_first_30":problems[:30],
            "limitations":[
                "PPG_Record has non-normalized acquisition-record units; not verified photodiode amps or AFE volts.",
                "PulseDB may have filtered continuous recordings before segmentation or at an earlier sample rate.",
                "Missing/discarded segments break contiguous context; the code never bridges those gaps.",
                "This script does not execute SBP or DBP models and does not determine physical AFE requirements.",
                "Do not interpret a candidate minimum mismatch as identification of the true author filter settings."]}
    with open(args.out_dir/"preprocessing_summary.json","w",encoding="utf-8") as f:
        json.dump(safe_numbers(report),f,indent=2)
    print("\n=== RAW-TO-MODEL PREPROCESSING VALIDATION ===")
    print(f"Subjects sampled: {report['subjects_sampled']} | Segments sampled: {len(sample_rows)} | Problems: {len(problems)}")
    print(f"Stored filtered->model min-max: {'PASS' if confident_minmax else 'NOT VERIFIED'}; max RMSE: {report['stored_filtered_to_model_minmax']['max_rmse']}")
    print(f"Samples with both neighbors: {n_both} / {len(sample_rows)}")
    if ranking:
        print('Best candidate raw->filtered hypothesis (NOT automatically proven):')
        print(' ',ranking[0]['candidate'], 'median normalized center RMSE:',ranking[0]['median_model_center_rmse'])
    print("Output:",args.out_dir.resolve())
    if problems:
        print("Warnings/errors: inspect preprocessing_summary.json")
    return 0 if sample_rows else 2

if __name__=="__main__":
    raise SystemExit(main())
