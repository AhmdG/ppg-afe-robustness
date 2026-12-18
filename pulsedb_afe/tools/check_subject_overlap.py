"""G0 lineage gate (Specification v2.0 LINEAGE_GATE): person overlap with the training file, one file = one person,
relation to the CalFree test subset.  Torch-free.

    # real data (Subset/Subject read from the .mat files; evaluation persons from the Delivery-A manifest)
    python -m pulsedb_afe.tools.check_subject_overlap --data-dir $PWD \
        --train-mat VitalDB_Train_Subset.mat --calfree-mat VitalDB_CalFree_Test_Subset.mat --out runs/lineage_result.json
    # or, if the .mat layout is not readable, give plain text/CSV lists (one ID per line / first column)
    python -m pulsedb_afe.tools.check_subject_overlap --data-dir $PWD --train-ids train_ids.txt --calfree-ids calfree_ids.txt
    # look at a .mat first
    python -m pulsedb_afe.tools.check_subject_overlap --inspect VitalDB_Train_Subset.mat

Person ID = Subj_Name with a trailing "_<digits>" record suffix removed, case/whitespace-normalised. Matching is done on
BOTH the normalised IDs and the raw names; either hit counts as overlap.
Exit codes: 0 G0 items 1 and 2 pass | 2 a G0 item fails | 3 input could not be read.
Limit (kept from the spec): matched on PulseDB subject IDs; assumes an ID identifies a patient, not one case/session.
"""
from __future__ import annotations
import argparse, json, os, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CFG = Path(__file__).resolve().parents[1] / "config"
SUFFIX = re.compile(r"_\d+$")
LIMIT = "matched on PulseDB subject IDs; assumes the ID identifies a patient (not a single case/session)"


def norm_raw(x) -> str:
    return str(x).strip().lower()


def person_id(x) -> str:
    return SUFFIX.sub("", norm_raw(x))


# ----------------------------------------------------------------------------------------- readers
def _decode_char(a) -> str:
    a = np.asarray(a)
    if a.dtype.kind in "SU":
        return "".join(map(str, a.ravel())).strip()
    return "".join(chr(int(c)) for c in a.ravel() if int(c) != 0).strip()


def read_subject_field(path: Path, group: str = "Subset", field: str = "Subject") -> list[str]:
    """Subset/Subject of a PulseDB .mat as a list of strings (one per segment). v7.3 (HDF5) and v7 supported."""
    import h5py
    if h5py.is_hdf5(str(path)):
        with h5py.File(path, "r") as f:
            if group not in f or field not in f[group]:
                raise KeyError(f"{path.name}: no {group}/{field}; top level = {list(f.keys())}, "
                               f"{group} = {list(f[group].keys()) if group in f else 'n/a'}")
            node = f[group][field]
            if h5py.check_dtype(ref=node.dtype) is not None:          # cell array of char arrays
                return [_decode_char(f[r][()]) for r in node[()].ravel(order="F") if r]
            arr = node[()]
            if arr.dtype.kind in "SUO":                              # string array
                return [x.decode() if isinstance(x, bytes) else str(x) for x in arr.ravel()]
            if arr.ndim == 2:                                         # char matrix (MATLAB stores it transposed)
                return ["".join(chr(int(c)) for c in col if int(c)).strip() for col in arr.T]
            return [_decode_char(arr)]
    from scipy.io import loadmat
    obj = loadmat(path, struct_as_record=False, squeeze_me=True)
    sub = getattr(obj[group], field)
    return [str(x).strip() for x in np.atleast_1d(sub).ravel()]


def inspect_mat(path: Path, max_items: int = 5):
    import h5py
    print(f"{path}: {'HDF5 (v7.3)' if h5py.is_hdf5(str(path)) else 'MATLAB v7 or older'}")
    if h5py.is_hdf5(str(path)):
        with h5py.File(path, "r") as f:
            def show(name, node):
                if isinstance(node, h5py.Dataset):
                    print(f"  {name}: dataset shape={node.shape} dtype={node.dtype}")
            f.visititems(show)
    try:
        s = read_subject_field(path)
        print(f"Subset/Subject -> {len(s)} entries, {len(set(s))} unique, first: {s[:max_items]}")
    except Exception as e:                                           # noqa: BLE001 - diagnostic tool
        print(f"Subset/Subject could not be read: {type(e).__name__}: {e}")


def read_id_list(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        col = next((c for c in df.columns if c.lower() in ("subject", "subj_name", "person", "id")), df.columns[0])
        return [str(x).strip() for x in df[col].dropna()]
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def eval_names_and_files(root: Path, cfg: dict) -> tuple[list[str], list[str]]:
    """Names / files of the Delivery-A eligible set (the evaluated subjects)."""
    from ..experiments.reference_validation import build_eligible
    ds, pp = cfg["dataset"], cfg["preprocessing"]
    el, _ = build_eligible(root / ds["manifest_csv"], root / ds["verification_csv"], float(pp["wave_rmse_threshold"]))
    g = el.groupby("subject_filename").Subj_Name.agg(lambda s: sorted(set(map(str, s))))
    files = sorted(g.index)
    names = sorted({n for v in g for n in v})
    return names, files


# ----------------------------------------------------------------------------------------- logic
def lineage(train_subjects, eval_names, eval_files, eval_name_by_file: dict | None, calfree_subjects=None) -> dict:
    train_raw = {norm_raw(x) for x in train_subjects}
    train_ppl = {person_id(x) for x in train_subjects}
    ev_raw = {norm_raw(x) for x in eval_names}
    ev_ppl: dict[str, set] = defaultdict(set)
    for n in eval_names:
        ev_ppl[person_id(n)].add(norm_raw(n))
    overlap_raw = sorted(ev_raw & train_raw)
    overlap_ppl = sorted(set(ev_ppl) & train_ppl)
    overlap = sorted(set(overlap_raw) | set(overlap_ppl))
    multi = {p: sorted(v) for p, v in ev_ppl.items() if len(v) > 1}
    # file <-> person: every file must map to exactly one person and every person to exactly one file
    persons_per_file, files_per_person = {}, defaultdict(set)
    if eval_name_by_file:
        for f, names in eval_name_by_file.items():
            ps = {person_id(n) for n in names}
            persons_per_file[f] = sorted(ps)
            for p in ps:
                files_per_person[p].add(f)
    multi_person_files = {f: p for f, p in persons_per_file.items() if len(p) > 1}
    multi_file_persons = {p: sorted(fs) for p, fs in files_per_person.items() if len(fs) > 1}
    one_to_one = (len(eval_files) == len(eval_names) == len(ev_ppl) and not multi and not multi_person_files
                  and not multi_file_persons)
    res = {
        "training_segments": len(train_subjects), "training_persons": len(train_ppl),
        "evaluation_names": len(ev_raw), "evaluation_files": len(set(eval_files)), "evaluation_persons": len(ev_ppl),
        "overlap_persons": len(overlap), "overlap_ids": overlap,
        "one_file_is_one_person": bool(one_to_one),
        "persons_with_several_names": multi, "files_with_several_persons": multi_person_files,
        "persons_in_several_files": multi_file_persons,
        "G0_item1_pass": len(overlap) == 0, "G0_item2_pass": bool(one_to_one),
        "limit": LIMIT,
    }
    if calfree_subjects is not None:
        cf_ppl = {person_id(x) for x in calfree_subjects}
        ev_set = set(ev_ppl)
        if ev_set == cf_ppl:
            rel, detail = "all", "the evaluated persons are exactly the CalFree test persons"
        elif ev_set < cf_ppl:
            rel, detail = "subset", f"evaluated persons are a proper subset ({len(ev_set)} of {len(cf_ppl)})"
        else:
            rel = "other"
            inter = len(ev_set & cf_ppl)
            detail = ("CalFree test persons are a proper subset of the evaluated persons" if cf_ppl < ev_set else
                      "disjoint from the CalFree test persons" if inter == 0 else "partial overlap with the CalFree test persons")
        res.update({"relation_to_CalFree_test_subset": rel, "relation_detail": detail,
                    "calfree_persons": len(cf_ppl), "evaluated_in_calfree": len(ev_set & cf_ppl),
                    "evaluated_not_in_calfree": len(ev_set - cf_ppl), "calfree_not_evaluated": len(cf_ppl - ev_set),
                    "calfree_overlap_with_training_persons": len(cf_ppl & train_ppl)})
    else:
        res["relation_to_CalFree_test_subset"] = None
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", type=Path, default=None, help="print the structure of a .mat and the Subset/Subject it exposes")
    ap.add_argument("--config", type=Path, default=CFG / "reference.yaml")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--train-mat", type=Path); ap.add_argument("--train-ids", type=Path)
    ap.add_argument("--calfree-mat", type=Path); ap.add_argument("--calfree-ids", type=Path)
    ap.add_argument("--eval-mat", type=Path, help="evaluate the persons listed in Subset/Subject of this .mat (e.g. VitalDB_AAMI_Test_Subset.mat)")
    ap.add_argument("--eval-ids", type=Path, help="one evaluation Subj_Name per line (instead of the manifest)")
    ap.add_argument("--eval-files", type=Path, help="with --eval-ids: CSV with columns Subj_Name,subject_filename")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.inspect:
        inspect_mat(a.inspect); return 0
    try:
        cfg = yaml.safe_load(open(a.config))
        root = Path(a.data_dir or os.environ.get("PULSEDB_DIR") or cfg["dataset"].get("data_dir") or ".")
        if a.eval_mat:
            names = sorted(set(read_subject_field(a.eval_mat)))
            by_file, files = None, list(names)         # one record per person assumed; file mapping not available from the .mat
        elif a.eval_ids:
            names = read_id_list(a.eval_ids)
            by_file = None
            if a.eval_files:
                m = pd.read_csv(a.eval_files)
                by_file = {f: sorted(set(map(str, g.Subj_Name))) for f, g in m.groupby("subject_filename")}
                files = sorted(by_file)
            else:
                files = list(names)         # unknown file mapping: assume one file per name
        else:
            names, files = eval_names_and_files(root, cfg)
            from ..experiments.reference_validation import build_eligible
            ds, pp = cfg["dataset"], cfg["preprocessing"]
            el, _ = build_eligible(root / ds["manifest_csv"], root / ds["verification_csv"], float(pp["wave_rmse_threshold"]))
            by_file = {f: sorted(set(map(str, g.Subj_Name))) for f, g in el.groupby("subject_filename")}
        if a.train_mat:
            train = read_subject_field(a.train_mat)
        elif a.train_ids:
            train = read_id_list(a.train_ids)
        else:
            raise SystemExit("need --train-mat or --train-ids")
        calfree = read_subject_field(a.calfree_mat) if a.calfree_mat else (read_id_list(a.calfree_ids) if a.calfree_ids else None)
    except SystemExit:
        raise
    except Exception as e:                                           # noqa: BLE001
        print(f"INPUT ERROR: {type(e).__name__}: {e}\nTry --inspect FILE.mat, or pass --train-ids/--calfree-ids text files.")
        return 3
    res = lineage(train, names, files, by_file, calfree)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2))
    show = {k: v for k, v in res.items() if k not in ("overlap_ids",)}
    show["overlap_ids"] = res["overlap_ids"][:20]
    print(json.dumps(show, indent=2))
    print("G0 item 1 (no overlap with training):", "PASS" if res["G0_item1_pass"] else "FAIL -> report as in-distribution evaluation")
    print("G0 item 2 (one file == one person)   :", "PASS" if res["G0_item2_pass"] else "FAIL -> bootstrap resamples records, not people")
    if res.get("relation_to_CalFree_test_subset") is not None:
        ok = res["G0_item1_pass"] and res["evaluated_in_calfree"] == 0
        print("Independent of training AND of the CalFree 144:", "PASS" if ok else "FAIL",
              f"(overlap with training={res['overlap_persons']}, in CalFree={res['evaluated_in_calfree']})")
    print("G0 item 3 (relation to CalFree test) :", res["relation_to_CalFree_test_subset"] or "OPEN (no CalFree list given)")
    indep = res.get("relation_to_CalFree_test_subset") is None or res["evaluated_in_calfree"] == 0 or a.eval_mat is None
    return 0 if (res["G0_item1_pass"] and res["G0_item2_pass"] and indep) else 2


if __name__ == "__main__":
    raise SystemExit(main())
