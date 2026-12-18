"""DATA-GATE-03: read-only subject-IDENTITY audit. Which VitalDB subjects were never used in training, Phase 1, Experiment 1 or the
AAMI sets?  Torch-free.  Reads ONLY identifier columns with h5py:
    PulseDB_Info.mat                       Dataset_Info/Subj_Name and Dataset_Info/Source
    VitalDB_{Train,CalBased_Test,CalFree_Test,AAMI_Test,AAMI_Cal}_Subset.mat    Subset/Subject
    VitalDB_CalBased_Test_Info.mat             VitalDB_CalBased_Test_Subset/{Subj_Name,Source}
It never reads BP labels, demographics, waveforms or predictions (a log of every dataset read is stored in the evidence file) and it
never falls back to scipy (that would load whole signal arrays): a non-HDF5 file is a STOP.

    python -m pulsedb_afe.tools.data_gate03 [--search-dir DIR ...] [--file NAME=PATH ...] [--out-dir DIR] [--hash-inputs]
                                            [--expected-json FILE] [--inspect-info]

Outputs (new folder, never reused; default <cwd>/runs/data_gate03/<stamp>/):
    data_gate03_report.md   data_gate03_evidence.json   unused_vital_subject_ids.txt
    (if any stop condition is triggered the list is written as unused_vital_subject_ids.UNVERIFIED.txt and must not be used)
A candidate identifier is NOT an eligible subject: nothing here says anything about waveforms, recordings or signal quality.
Exit codes: 0 audit complete, no stop condition | 2 audit complete, at least one stop condition | 3 input error.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, os, re, secrets, sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

from .check_subject_overlap import norm_raw, person_id

INFO = "PulseDB_Info.mat"
SUBSETS = {"train": "VitalDB_Train_Subset.mat", "calbased": "VitalDB_CalBased_Test_Subset.mat", "calfree": "VitalDB_CalFree_Test_Subset.mat",
           "aami_test": "VitalDB_AAMI_Test_Subset.mat", "aami_cal": "VitalDB_AAMI_Cal_Subset.mat"}
EXPECTED = {"info_entries_total": 5361, "info_vitaldb": 2938, "info_mimic": 2423,
            "train": 1293, "calbased": 1293, "train_and_calbased": 1293, "calfree": 144, "aami_test": 116, "aami_cal": 116, "aami_test_and_cal": 116,
            "previously_used_distinct": 1553, "unused_vital": 1385}
ALLOWED_READS = {
    ("Dataset_Info", "Subj_Name"), ("Dataset_Info", "Source"),
    ("Subset", "Subject"),
    ("VitalDB_CalBased_Test_Subset", "Subj_Name"),
    ("VitalDB_CalBased_Test_Subset", "Source"),
}
FORMATS = (("p######_n", re.compile(r"^p\d{6}_\d+$")), ("p######", re.compile(r"^p\d{6}$")))
HASH_LIMIT = 1 << 30


class StopInput(Exception):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ locating inputs
def locate(names: dict, search_dirs, overrides: dict, max_depth: int = 5):
    """name -> {'chosen': Path|None, 'candidates': [Path], 'ambiguous': bool}. Case-insensitive file-name match; nothing is assumed."""
    res = {}
    want = {k: v.lower() for k, v in names.items()}
    found = {k: [] for k in names}
    for k, v in overrides.items():
        if k in found:
            found[k] = [Path(v).expanduser()]
    todo = {k for k in names if not found[k]}
    for base in search_dirs:
        base = Path(base).expanduser()
        if not base.is_dir() or not todo:
            continue
        b_depth = len(base.parts)
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if not d.startswith(".") and len(Path(root, d).parts) - b_depth <= max_depth]
            for f in files:
                for k in list(todo):
                    if f.lower() == want[k]:
                        found[k].append(Path(root, f))
    for k, c in found.items():
        uniq = []
        for p in c:
            rp = p.resolve()
            if rp not in [u.resolve() for u in uniq] and p.is_file():
                uniq.append(p)
        # the same file reachable through two paths is not ambiguous; different files are
        distinct = {(u.stat().st_size, u.stat().st_mtime_ns) for u in uniq}
        res[k] = {"chosen": uniq[0] if len(distinct) == 1 and uniq else None, "candidates": [str(u) for u in uniq], "ambiguous": len(distinct) > 1}
    return res


# ------------------------------------------------------------------------------------------ reading identifier columns only
def _decode(a) -> str:
    a = np.asarray(a)
    if a.dtype.kind in "iu":
        return "".join(chr(int(x)) for x in a.ravel(order="F") if int(x) != 0).strip()
    if a.dtype.kind in "SU":
        return "".join(x.decode() if isinstance(x, bytes) else str(x) for x in a.ravel(order="F")).strip()
    if a.dtype.kind == "O" and a.size == 1:
        return _decode(a.item())
    if a.dtype.kind in "f":
        return str(a.ravel()[0]).strip() if a.size == 1 else ""
    raise StopInput(f"cannot decode element of dtype {a.dtype}")


def read_text_column(f: h5py.File, group: str, field: str, log: list, expected_n: int | None = None) -> list[str]:
    if (group, field) not in ALLOWED_READS:
        raise StopInput(f"refusing to read {group}/{field}: not an identifier column")
    if group not in f or field not in f[group]:
        raise StopInput(f"{group}/{field} not found; top level {list(f.keys())[:10]}, {group} = {list(f[group].keys())[:15] if group in f else 'n/a'}")
    node = f[group][field]
    log.append({"file": f.filename, "dataset": f"{group}/{field}", "shape": list(node.shape), "dtype": str(node.dtype)})
    if h5py.check_dtype(ref=node.dtype) is not None:
        return [_decode(f[r][()]) for r in node[()].ravel(order="F") if r]
    arr = node[()]
    if arr.dtype.kind in "SUO":
        return [_decode(x) for x in arr.ravel(order="F")]
    if arr.dtype.kind in "iuf":
        if arr.ndim <= 1 or 1 in arr.shape:
            return [str(x) for x in arr.ravel(order="F")]
        if arr.ndim == 2 and arr.dtype.kind in "iu":                                          # MATLAB char matrix stored transposed
            cols = [_decode(c) for c in arr.T]; rows = [_decode(r) for r in arr]
            if expected_n is not None:
                return cols if len(cols) == expected_n else rows
            return cols
    raise StopInput(f"{group}/{field}: unsupported layout shape {arr.shape} dtype {arr.dtype}")


def read_ids(path: Path, group: str, fields: list[str], log: list):
    if not h5py.is_hdf5(str(path)):
        raise StopInput(f"{path.name} is not an HDF5 (v7.3) file: reading it would need the MATLAB v7 reader, which loads whole arrays. STOP.")
    with h5py.File(path, "r") as f:
        out, n0 = [], None
        for fld in fields:
            col = read_text_column(f, group, fld, log, n0)
            n0 = n0 if n0 is not None else len(col)
            out.append(col)
        return out


def read_calbased_ids(path: Path, log: list) -> list[str]:
    """Use the full subset, or the exact CalBased _Info.mat identity-only alternative."""
    if path.name.casefold() != "vitaldb_calbased_test_info.mat":
        return read_ids(path, "Subset", ["Subject"], log)[0]
    names, sources = read_ids(path, "VitalDB_CalBased_Test_Subset", ["Subj_Name", "Source"], log)
    if len(names) != len(sources):
        raise StopInput(f"CalBased metadata name/source length mismatch: {len(names)} vs {len(sources)}")
    if not names or any(not name.strip() for name in names):
        raise StopInput("CalBased metadata has missing or empty subject names")
    source_counts = Counter(source.strip().casefold() for source in sources)
    if set(source_counts) != {"vitaldb"}:
        raise StopInput(f"CalBased metadata must contain only VitalDB sources; found {dict(source_counts)}")
    return names


def inspect_info(path: Path):
    with h5py.File(path, "r") as f:
        print(path, "top level:", list(f.keys()))
        if "Dataset_Info" in f:
            for k, v in f["Dataset_Info"].items():
                print(f"  Dataset_Info/{k}: shape {getattr(v, 'shape', '')} dtype {getattr(v, 'dtype', '')}")


# ------------------------------------------------------------------------------------------ analysis
def fmt_class(s: str) -> str:
    for name, rx in FORMATS:
        if rx.match(s.lower()):
            return name
    return "other"


def keyed(raw_list, source):
    """normalised key = (source, person-level id); raw value kept for audit."""
    return [((source, person_id(r)), r) for r in raw_list]


def collisions(pairs):
    m = defaultdict(set)
    for k, r in pairs:
        m[k].add(r)
    return {k: sorted(v) for k, v in m.items() if len(v) > 1}


def analyse(info_names, info_sources, subsets: dict, vital_values: list[str] | None, expected: dict) -> dict:
    out = {"stop": {}, "checks": []}
    def chk(name, got, exp, informational=False):
        out["checks"].append({"name": name, "found": got, "expected": exp, "status": "PASS" if got == exp else "FAIL", "claimed_by_prior_inspection": informational})
    if len(info_names) != len(info_sources):
        raise StopInput(f"Info columns differ in length: Subj_Name {len(info_names)} vs Source {len(info_sources)}")
    src_counts = Counter(info_sources)
    out["info_source_values"] = dict(src_counts)
    if vital_values is None:
        vital_values = [s for s in src_counts if "vital" in s.lower()]
        mimic_values = [s for s in src_counts if "mimic" in s.lower()]
    else:
        mimic_values = [s for s in src_counts if s not in vital_values]
    unknown = [s for s in src_counts if s not in vital_values and s not in mimic_values]
    out["vital_source_values"], out["mimic_source_values"], out["unrecognised_source_values"] = vital_values, mimic_values, unknown
    out["stop"]["S2 identifier formats / source labels cannot be interpreted reliably"] = []
    if not vital_values:
        out["stop"]["S2 identifier formats / source labels cannot be interpreted reliably"].append(f"no Source value identifies VitalDB (values found: {dict(src_counts)}); give --vital-source-values")
    if unknown:
        out["stop"]["S2 identifier formats / source labels cannot be interpreted reliably"].append(f"unrecognised Source values {unknown}")
    vit_pairs, mim_pairs = [], []
    for n, s in zip(info_names, info_sources):
        (vit_pairs if s in vital_values else mim_pairs).append((("VitalDB", person_id(n)), n) if s in vital_values else (("MIMIC", person_id(n)), n))
    vital_keys = {k for k, _ in vit_pairs}; mimic_keys = {k[1] for k, _ in mim_pairs}
    out["info"] = {"entries_total": len(info_names), "entries_vitaldb": len(vit_pairs), "entries_mimic": len(mim_pairs),
                   "distinct_normalised_vitaldb": len(vital_keys), "distinct_normalised_mimic": len(mimic_keys),
                   "raw_duplicates_vitaldb": len(vit_pairs) - len({r for _, r in vit_pairs}),
                   "ids_in_both_sources": sorted({k[1] for k in vital_keys} & mimic_keys)[:20], "n_ids_in_both_sources": len({k[1] for k in vital_keys} & mimic_keys)}
    chk("Info entries (all sources)", len(info_names), expected["info_entries_total"], True)
    chk("Info VitalDB entries", len(vit_pairs), expected["info_vitaldb"], True)
    chk("Info MIMIC entries", len(mim_pairs), expected["info_mimic"], True)
    chk("Info VitalDB distinct normalised identifiers", len(vital_keys), len(vit_pairs))
    # subsets
    S, rawS, fmt = {}, {}, {}
    for k, lst in subsets.items():
        pairs = keyed(lst, "VitalDB")
        S[k] = {key for key, _ in pairs}; rawS[k] = {norm_raw(r) for _, r in pairs}
        fmt[k] = dict(Counter(fmt_class(r) for r in set(lst)))
    out["subset_segments"] = {k: len(v) for k, v in subsets.items()}
    out["formats"] = {"info_vitaldb": dict(Counter(fmt_class(r) for _, r in vit_pairs)), "info_mimic": dict(Counter(fmt_class(r) for _, r in mim_pairs)), **{k: v for k, v in fmt.items()}}
    bad_fmt = {k: v.get("other", 0) for k, v in out["formats"].items() if k != "info_mimic" and v.get("other", 0)}
    if bad_fmt:
        out["stop"]["S2 identifier formats / source labels cannot be interpreted reliably"].append(f"identifiers outside the p###### / p######_n patterns: {bad_fmt}")
    chk("Train subjects", len(S["train"]), expected["train"]); chk("CalBased subjects", len(S["calbased"]), expected["calbased"])
    chk("Train ∩ CalBased", len(S["train"] & S["calbased"]), expected["train_and_calbased"])
    chk("Train == CalBased as sets", S["train"] == S["calbased"], True)
    chk("CalFree subjects", len(S["calfree"]), expected["calfree"]); chk("AAMI_Test subjects", len(S["aami_test"]), expected["aami_test"])
    chk("AAMI_Cal subjects", len(S["aami_cal"]), expected["aami_cal"]); chk("AAMI_Test ∩ AAMI_Cal", len(S["aami_test"] & S["aami_cal"]), expected["aami_test_and_cal"])
    A, Bc, C = S["train"] | S["calbased"], S["calfree"], S["aami_test"] | S["aami_cal"]
    chk("Main populations pairwise overlap: (Train∪CalBased)∩CalFree", len(A & Bc), 0)
    chk("Main populations pairwise overlap: (Train∪CalBased)∩AAMI", len(A & C), 0)
    chk("Main populations pairwise overlap: CalFree∩AAMI", len(Bc & C), 0)
    used = A | Bc | C
    chk("Previously represented distinct subjects", len(used), expected["previously_used_distinct"])
    missing = sorted(k[1] for k in used - vital_keys)
    out["used_missing_from_inventory"] = {"count": len(missing), "examples": missing[:20]}
    chk("Previously used subjects missing from the VitalDB inventory", len(missing), 0)
    unused = sorted(vital_keys - used)
    chk("Candidate unused VitalDB identifiers", len(unused), expected["unused_vital"], True)
    chk("Inventory − used = |inventory| − |used ∩ inventory|", len(unused), len(vital_keys) - len(used & vital_keys))
    ovl = {"normalised": {k: len(set(unused) & s) for k, s in S.items()}, "raw_string_level": {}}
    unused_raw = {norm_raw(r) for k, r in vit_pairs if k in set(unused)}
    ovl["raw_string_level"] = {k: len(unused_raw & r) for k, r in rawS.items()}
    out["candidate_overlap_with_used"] = ovl
    chk("Candidates overlapping any used population (normalised)", sum(ovl["normalised"].values()), 0)
    chk("Candidates overlapping any used population (raw strings)", sum(ovl["raw_string_level"].values()), 0)
    # normalisation collisions
    col_inv = collisions(vit_pairs); col_used = {k: collisions(keyed(lst, "VitalDB")) for k, lst in subsets.items()}
    out["collisions"] = {"inventory": {f"{k[1]}": v for k, v in list(col_inv.items())[:20]}, "n_inventory": len(col_inv),
                         "used": {k: {f"{kk[1]}": vv for kk, vv in list(v.items())[:20]} for k, v in col_used.items()}, "n_used": {k: len(v) for k, v in col_used.items()}}
    chk("Normalisation merges distinct raw identifiers in the inventory", len(col_inv), 0)
    chk("Normalisation merges distinct raw identifiers in the subset files", sum(len(v) for v in col_used.values()), 0)
    # raw vs normalised membership
    raw_inv = {norm_raw(r) for _, r in vit_pairs}
    out["membership"] = {"used_found_in_inventory_normalised": len(used & vital_keys), "used_found_in_inventory_raw_string": len(set().union(*rawS.values()) & raw_inv),
                         "used_total": len(used)}
    # stop conditions
    failed = [c["name"] for c in out["checks"] if c["status"] == "FAIL"]
    out["stop"]["S1 expected populations cannot be reconciled"] = failed
    out["stop"]["S3 previously used subjects missing from the metadata"] = [f"{len(missing)} missing"] if missing else []
    out["stop"]["S4 normalisation produces ambiguous identities"] = ([f"inventory collisions {len(col_inv)}"] if col_inv else []) + [f"{k}: {len(v)}" for k, v in col_used.items() if v]
    out["unused"] = [k[1] for k in unused]
    out["unused_raw_pairs"] = sorted([(r, k[1]) for k, r in vit_pairs if k in set(unused)])
    return out


# ------------------------------------------------------------------------------------------ report
def report(res: dict, prov: dict, valid: bool, txt_name: str, txt_sha: str, stamp: str) -> str:
    st = res["stop"]; triggered = {k: v for k, v in st.items() if v}
    L = [f"# DATA-GATE-03: VitalDB subject-identity audit ({stamp})", "",
         "Read-only identity audit. Only approved subject-identity and source columns were read (including CalBased `Subj_Name`/`Source` when the metadata alternative is used). No BP labels, demographics, waveforms or predictions were read, no experiment was run, and no existing file was changed.", "",
         "## 1. Result", ""]
    n_un = len(res["unused"])
    if triggered:
        L += [f"**STOP: {len(triggered)} stop condition(s) triggered.** {n_un} candidate identifiers were computed, but the list is **NOT VALID for use** and was written as `{txt_name}`.", ""]
    else:
        L += [f"**All expected relationships were confirmed. {n_un} VitalDB identifiers are unused** (never in training, CalBased, CalFree, AAMI_Test or AAMI_Cal). List: `{txt_name}` (sha256 `{txt_sha}`).", ""]
    L += ["**These are unused subject IDENTIFIERS. They are not eligible subjects.** Nothing here shows that a candidate has any usable PPG recording, enough windows, adequate signal quality, or valid labels. Why these subjects were left out of every PulseDB subset is not established by this audit; they may differ systematically from the used subjects (for example fewer or poorer recordings), which would matter for generalisation.", "",
          "## 2. Checks (expected values come from the prior inspection and from the dataset description; none was forced)", "", "| Check | Found | Expected | Status |", "|---|---|---|---|"]
    for c in res["checks"]:
        L.append(f"| {c['name']}{' (claimed earlier)' if c['claimed_by_prior_inspection'] else ''} | {c['found']} | {c['expected']} | **{c['status']}** |")
    i = res["info"]
    L += ["", "## 3. Inventory (PulseDB_Info.mat)", "",
          f"- Source values and counts: {res['info_source_values']}; read as VitalDB: {res['vital_source_values']}; as MIMIC: {res['mimic_source_values']}; unrecognised: {res['unrecognised_source_values']}.",
          f"- Entries: {i['entries_total']} total, {i['entries_vitaldb']} VitalDB, {i['entries_mimic']} MIMIC; distinct normalised VitalDB identifiers {i['distinct_normalised_vitaldb']}; raw duplicates among VitalDB {i['raw_duplicates_vitaldb']}.",
          f"- Identifier strings present in both sources: {i['n_ids_in_both_sources']}. The comparison keys carry the source label, so they cannot collide; the strings themselves could.",
          "", "## 4. Normalisation and formats", "",
          "Identifiers are compared as (source, person-level id): lower-cased, whitespace-stripped, a trailing `_<digits>` record suffix removed (the convention of `check_subject_overlap.py`). Original strings are kept in the evidence file.",
          f"- Formats found: {res['formats']}.",
          f"- Collisions (distinct raw strings merged into one key): inventory {res['collisions']['n_inventory']}; subset files {res['collisions']['n_used']}.",
          f"- Used subjects found in the inventory: {res['membership']['used_found_in_inventory_normalised']} of {res['membership']['used_total']} by normalised key; by exact raw string {res['membership']['used_found_in_inventory_raw_string']}. Missing from the inventory: {res['used_missing_from_inventory']['count']} {res['used_missing_from_inventory']['examples']}.",
          f"- Overlap of the candidate set with each used population (normalised / raw string): {res['candidate_overlap_with_used']['normalised']} / {res['candidate_overlap_with_used']['raw_string_level']}.", "",
          "## 5. Stop conditions", ""]
    for k, v in st.items():
        L.append(f"- {k}: " + ("**TRIGGERED**: " + "; ".join(map(str, v))[:400] if v else "not triggered"))
    L += ["", "## 6. What this does and does not allow", "",
          "- It identifies identifiers only. Waveform eligibility (recording availability, number of valid windows, context support, signal quality) is **not established** and needs predefined criteria applied to per-subject files that are not yet downloaded.",
          "- Eligibility must be fixed by predefined recording-availability and signal-quality criteria, never by how well a subject's blood pressure is predicted.",
          "- A new Phase-2 protocol must be frozen before any prediction is generated on any candidate.",
          "- Nothing in this audit authorises downloading, inference or a Phase-2 run.", "",
          "## 7. Inputs", ""]
    for k, v in prov["inputs"].items():
        L.append(f"- `{k}`: `{v['path']}` size {v['size']} mtime {v['mtime_utc']} sha256 {v['sha256'] or 'not computed (' + v.get('hash_note', '') + ')'}; candidates found {len(v['candidates'])}")
    L += ["", f"Datasets read: {sorted({d['dataset'] for d in prov['datasets_read']})}. Input files unchanged during the run: {prov['inputs_unchanged']}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search-dir", type=Path, action="append", default=[], help="folder to search recursively (depth 5) for the input files; repeatable")
    ap.add_argument("--file", action="append", default=[], metavar="KEY=PATH", help=f"explicit path; KEY in info, {', '.join(SUBSETS)}")
    ap.add_argument("--vital-source-values", nargs="*", default=None, help="Source values that mean VitalDB (default: any containing 'vital')")
    ap.add_argument("--expected-json", type=Path, help="override the expected counts (keys as in EXPECTED)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--hash-inputs", action="store_true", help="also SHA-256 the large inputs (the 14 GB training file takes minutes)")
    ap.add_argument("--inspect-info", action="store_true")
    a = ap.parse_args(argv)
    names = {"info": INFO, **SUBSETS}
    overrides = dict(x.split("=", 1) for x in a.file)
    dirs = list(a.search_dir) or [Path.cwd(), Path.cwd().parent]
    loc = locate(names, dirs, overrides)
    problems = [f"{k}: " + ("several DIFFERENT files found " + str(v["candidates"]) if v["ambiguous"] else "not found") for k, v in loc.items() if v["chosen"] is None]
    if problems:
        print("INPUT ERROR (files not resolved; searched " + ", ".join(map(str, dirs)) + "):\n  " + "\n  ".join(problems) + "\nUse --search-dir or --file KEY=PATH.")
        return 3
    if a.inspect_info:
        inspect_info(loc["info"]["chosen"]); return 0
    expected = dict(EXPECTED)
    if a.expected_json:
        expected.update(json.loads(a.expected_json.read_text()))
    now = dt.datetime.now(dt.timezone.utc); stamp = now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond:06d}Z_" + secrets.token_hex(3)
    out_dir = a.out_dir or (Path.cwd() / "runs" / "data_gate03" / stamp)
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"INPUT ERROR: {out_dir} already exists; audit outputs are never overwritten (use a new --out-dir)."); return 3
    snap = {k: (v["chosen"].stat().st_size, v["chosen"].stat().st_mtime_ns) for k, v in loc.items()}
    log: list = []
    try:
        info_names, info_src = read_ids(loc["info"]["chosen"], "Dataset_Info", ["Subj_Name", "Source"], log)
        subsets = {
            k: (read_calbased_ids(loc[k]["chosen"], log) if k == "calbased"
                else read_ids(loc[k]["chosen"], "Subset", ["Subject"], log)[0])
            for k in SUBSETS
        }
        res = analyse(info_names, info_src, subsets, a.vital_source_values, expected)
    except StopInput as e:
        print(f"STOP (input cannot be read safely): {e}")
        (out_dir / "data_gate03_evidence.json").write_text(json.dumps({"stop": str(e), "datasets_read": log}, indent=2))
        return 2
    inputs = {}
    for k, v in loc.items():
        p = v["chosen"]; sz = p.stat().st_size
        do = a.hash_inputs or sz <= HASH_LIMIT
        inputs[k] = {"path": str(p), "size": sz, "mtime_utc": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).isoformat(timespec="seconds"),
                     "sha256": sha256_file(p) if do else None, "hash_note": "" if do else "larger than 1 GiB; use --hash-inputs", "candidates": v["candidates"]}
    unchanged = snap == {k: (v["chosen"].stat().st_size, v["chosen"].stat().st_mtime_ns) for k, v in loc.items()}
    prov = {"inputs": inputs, "datasets_read": log, "inputs_unchanged": unchanged}
    allowed = all(tuple(d["dataset"].split("/")) in ALLOWED_READS for d in log)
    valid = not any(res["stop"].values()) and unchanged and allowed
    txt_name = "unused_vital_subject_ids.txt" if valid else "unused_vital_subject_ids.UNVERIFIED.txt"
    txt = out_dir / txt_name
    txt.write_text("\n".join(res["unused"]) + ("\n" if res["unused"] else ""))
    txt_sha = sha256_file(txt)
    rep = out_dir / "data_gate03_report.md"
    rep.write_text(report(res, prov, valid, txt_name, txt_sha, stamp))
    ev = {"created_utc": now.isoformat(timespec="seconds"), "stamp": stamp, "valid_for_use": bool(valid), "only_identifier_columns_read": allowed,
          "inputs_unchanged": unchanged, "expected": expected, "checks": res["checks"], "stop_conditions": res["stop"], "info": res["info"], "info_source_values": res["info_source_values"],
          "formats": res["formats"], "subset_segments": res["subset_segments"], "collisions": res["collisions"], "membership": res["membership"],
          "used_missing_from_inventory": res["used_missing_from_inventory"], "candidate_overlap_with_used": res["candidate_overlap_with_used"],
          "n_candidates": len(res["unused"]), "candidate_original_to_normalised": res["unused_raw_pairs"], "provenance": prov,
          "outputs": {"data_gate03_report.md": {"sha256": sha256_file(rep)}, txt_name: {"sha256": txt_sha}},
          "note": "Identifiers only. Candidate identifiers are not eligible subjects; waveform eligibility is not established."}
    evp = out_dir / "data_gate03_evidence.json"; evp.write_text(json.dumps(ev, indent=2, default=str))
    print(rep.read_text()); print("outputs:"); [print(f"  {sha256_file(p)}  {p}") for p in (rep, txt, evp)]
    print("valid_for_use:", valid, "| candidates:", len(res["unused"]))
    return 0 if valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
