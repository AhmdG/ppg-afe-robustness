#!/usr/bin/env python3
"""P3-G0-01 v1.0: lineage gate G0 on the 580 Phase-3 positions, BEFORE any Stage-3B screening.

Specification v3.0 (COHORT_3B.lineage_gate) and p3_protocol_FROZEN.yaml: "G0 items 1-2 of v2.0 LINEAGE_GATE on all 580 before
screening; CalBased per D-9". This wrapper runs that check with the package's own, unchanged code
(pulsedb_afe/tools/check_subject_overlap.py, SHA-256 aa779247..., the value pinned by P2-SCREEN-01): its Subset/Subject reader
and its person-ID normalisation (trailing "_<digits>" removed, case/whitespace normalised). The tool's main() is NOT called,
because it prints overlapping identifiers; this wrapper prints and writes counts only.

  item 1  no Phase-3 person appears in VitalDB_Train_Subset.mat (also checked, as in Addendum 1 s.5: CalFree test,
          AAMI-Cal, AAMI-Test; and the CalBased test subset if its file is present, D-9);
  item 2  at list level: 580 distinct identifiers of the form p + 6 digits, 580 distinct persons. Per file it is enforced again
          at screening (P2-SCREEN-01 screen_file: one SubjectID per file, equal to the filename identity).
Each subset file is identified by name, its SHA-256 recorded and compared with the values on record (full or the shortened
form of Addendum 1 s.5), and its segment and person counts compared with Addendum 1 s.5. Opens NO recording.
Writes a new folder with g0_result.json and run_manifest.json. Exit codes: 0 pass; 2 a check fails; 3 input missing/unreadable.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import types

VERSION = "P3-G0-01 v1.0"
EXPECTED_TOOL = "aa7792478859e6961061eb05c1643164cc4ab241cd66f44d89df2b6463c358b4"
P3_ORDER_SHA256 = "402b939c263dad61a20f2f5621e223c06ea14e14ad428e2e57bec8a924f1b3cd"
N_POOL = 580
ID_RE = re.compile(r"^p\d{6}$")
# Addendum 1 s.5: (segments, persons) and SHA-256 as recorded there (full, or (prefix, suffix) of the shortened form)
SUBSETS = {
    "VitalDB_Train_Subset.mat": {"segments": 465480, "persons": 1293, "sha": ("20f19685", "b14d002")},
    "VitalDB_CalFree_Test_Subset.mat": {"segments": 57600, "persons": 144, "sha": ("f0dffa67", "f4a00a")},
    "VitalDB_AAMI_Cal_Subset.mat": {"segments": 70212, "persons": 116, "sha": ("bc68fc23", "84dcde")},
    "VitalDB_AAMI_Test_Subset.mat": {"segments": 666, "persons": 116,
                                     "sha": "af1c1444d03da58cd24e6d4c8eaad43c64f3d015bead9509256f30ac7744d0c9"},
}
OPTIONAL_CALBASED = "VitalDB_CalBased_Test_Subset.mat"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_tool(pkg_root):
    p = os.path.join(pkg_root, "tools", "check_subject_overlap.py")
    src = open(p, "rb").read()
    if hashlib.sha256(src).hexdigest() != EXPECTED_TOOL:
        raise SystemExit("REFUSED: tools/check_subject_overlap.py differs from its pinned SHA-256")
    mod = types.ModuleType("p3_g0_check_subject_overlap")
    mod.__file__ = p
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


def sha_ok(got, rec):
    return got == rec if isinstance(rec, str) else (got.startswith(rec[0]) and got.endswith(rec[1]))


def find_subsets(subset_dir):
    found = {}
    for n in list(SUBSETS) + [OPTIONAL_CALBASED]:
        p = os.path.join(subset_dir, n)
        if os.path.isfile(p):
            found[n] = p
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--pkg-root", "--order", "--subset-dir", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    T = load_tool(os.path.realpath(a.pkg_root))
    res = {"version": VERSION, "checks": {}, "subsets": {}}
    # Phase-3 order (canonical one-id-per-line form, hash first)
    if sha_file(a.order) != P3_ORDER_SHA256:
        print("REFUSED: p3_screening_order.txt differs from the frozen SHA-256"); return 3
    ids = [l.strip() for l in open(a.order, encoding="utf-8") if l.strip()]
    if hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != P3_ORDER_SHA256:
        print("REFUSED: p3_screening_order.txt is not in the canonical one-id-per-line form"); return 3
    persons = {T.person_id(x) for x in ids}
    raw = {T.norm_raw(x) for x in ids}
    item2 = len(ids) == N_POOL and len(set(ids)) == N_POOL and all(ID_RE.match(x) for x in ids) and len(persons) == N_POOL
    res["checks"]["item2_list_level"] = {"n_ids": len(ids), "n_distinct": len(set(ids)), "n_persons": len(persons), "pass": item2,
                                         "per_file": "enforced at screening (P2-SCREEN-01 screen_file identity rule)"}
    # subsets
    found = find_subsets(a.subset_dir)
    missing = [n for n in SUBSETS if n not in found]
    ok = item2 and not missing
    for n, p in found.items():
        h = sha_file(p)
        try:
            subj = T.read_subject_field(T.Path(p))
        except Exception as e:                                   # noqa: BLE001
            print(f"INPUT ERROR: {n}: {type(e).__name__}"); return 3
        s_raw = {T.norm_raw(x) for x in subj}
        s_ppl = {T.person_id(x) for x in subj}
        overlap = len((persons & s_ppl) | (raw & s_raw))
        entry = {"sha256": h, "segments": len(subj), "persons": len(s_ppl), "overlap_persons_with_phase3": overlap}
        if n in SUBSETS:
            exp = SUBSETS[n]
            entry.update(sha_matches_record=sha_ok(h, exp["sha"]), counts_match_addendum1=(len(subj), len(s_ppl)) == (exp["segments"], exp["persons"]))
            ok &= entry["sha_matches_record"] and entry["counts_match_addendum1"]
        ok &= overlap == 0
        res["subsets"][n] = entry
    res["checks"]["missing_required_subsets"] = missing
    res["checks"]["calbased"] = "checked (file present)" if OPTIONAL_CALBASED in found else "file not present: D-9 limitation"
    res["checks"]["item1_pass"] = bool(not missing and all(v["overlap_persons_with_phase3"] == 0 for v in res["subsets"].values()))
    res["G0_pass"] = bool(ok)
    res["limit"] = T.LIMIT
    root = os.path.realpath(a.out_root)
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, f"p3_g0_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "g0_result.json"), "x") as f:
        json.dump(res, f, indent=2)
    man = {"version": VERSION, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_opened": 0,
           "tool_sha256": sha_file(os.path.abspath(__file__)), "check_subject_overlap_sha256": EXPECTED_TOOL,
           "inputs_sha256": {"p3_screening_order.txt": P3_ORDER_SHA256, **{n: v["sha256"] for n, v in res["subsets"].items()}},
           "G0_pass": res["G0_pass"], "outputs_sha256": {"g0_result.json": sha_file(os.path.join(out, "g0_result.json"))}}
    with open(os.path.join(out, "run_manifest.json"), "x") as f:
        json.dump(man, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"G0 on the 580: {'PASS' if res['G0_pass'] else 'FAIL -> returns to the PI'}")
    print(f"written: {out}\nrun_manifest.json sha256: {sha_file(os.path.join(out, 'run_manifest.json'))}")
    return 0 if res["G0_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
