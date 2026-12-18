#!/usr/bin/env python3
"""P2-SCREEN-01 close-out: consolidated, hashed record of the selected Phase-2 cohort (v1.0). Read-only.

Opens NO recording (it only stats candidate files for the access audit), reads no label or outcome. It re-verifies and
combines:
  * the frozen protocol (hash) and the three allocation lists (hashes);
  * exactly one screen run per batch 1..B, where batches 1..B-1 ended COMPLETED_BATCH and batch B ended
    STOP_N_TARGET_REACHED, and no screen run exists for any batch after B; each run folder must verify and list its
    batch's subjects in screening order;
  * the D-S1 re-assessment folder(s) of batch 1 (at most one), with its inspection folder;
  * the access audit over the whole screening period.
It checks that the SELECTED subjects are exactly the first N_target ELIGIBLE subjects in screening order.

Writes a new folder p2_cohort_record_<UTC>_<hex>/:
  selected_cohort.txt          N_target ids in screening order, one per line (SHA-256 in the manifest)
  final_status.csv             one row per screening position up to the stop (final status after re-assessment)
  screening_flow.csv           counts per batch and in total
  access_audit.json            p2_access_audit result
  P2_SCREENING_COMPLETION_RECORD_DRAFT.md   for PI review and signature
  run_manifest.json, SHA256SUMS.txt
Exit 0 = record written, 2 = refused (nothing usable written; returns to the PI).
"""
import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import re
import secrets
import types

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "p2_cohort_record/1.0"
EXPECTED_V11_SHA256 = "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657"
EXPECTED_AUDIT_SHA256 = "9b73cf833d4b09d2c818b59156f95938e9f6402866641cf5a0b4d0ec88828a05"
CATS = ["ELIGIBLE", "INELIGIBLE_FEWER_THAN_MIN_WINDOWS", "INELIGIBLE_SINGLE_WINDOW", "EXCLUDE_MULTIPLE_CASES", "UNRESOLVED", "NOT_ASSESSED"]


def _load(fn, name, sha):
    p = os.path.join(HERE, fn)
    loaded = sys.modules.get(name)
    src = open(p, "rb").read()
    if hashlib.sha256(src).hexdigest() != sha:
        raise SystemExit(f"REFUSED: {fn} hash mismatch")
    if loaded is not None and os.path.realpath(getattr(loaded, "__file__", "")) == os.path.realpath(p):
        return loaded
    mod = types.ModuleType(name)
    mod.__file__ = p
    sys.modules[name] = mod
    exec(compile(src, p, "exec"), mod.__dict__)
    return mod


class Refused(RuntimeError):
    pass


def _verified(V, d):
    with contextlib.redirect_stdout(io.StringIO()):
        return V.verify(d) == 0


def build(a, V, AA):
    import yaml
    chk = {}
    psha = V.sha_file(a.protocol)
    if psha != V.EXPECTED["protocol_sha256"]:
        raise Refused("protocol hash differs from the freeze record")
    P = yaml.safe_load(open(a.protocol, encoding="utf-8"))
    n_target = P["planning"]["N_target"]
    if n_target != V.FROZEN_RULES["N_target"]:
        raise Refused("N_target in the protocol differs")
    bs, pool = P["selection"]["screening_batch_size"], P["selection"]["screening_pool"]
    lists = {}
    for fn, key in (("reserve_ids.txt", "reserve_ids_sha256"), ("screening_order.txt", "screening_order_sha256"), ("pilots.txt", "pilots_sha256")):
        fp = os.path.join(a.allocation_dir, fn)
        if V.sha_file(fp) != V.EXPECTED[key]:
            raise Refused(f"{fn} hash mismatch")
        lists[fn] = V.read_list(fp)
    order = lists["screening_order.txt"]
    chk["protocol_sha256"], chk["N_target"] = psha, n_target
    # ---- screen runs
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.runs_root, "p2_screen_b*_screen_*"))):
        b = int(re.match(r"p2_screen_b(\d+)_screen_", os.path.basename(d)).group(1))
        runs.setdefault(b, []).append(d)
    if not runs:
        raise Refused("no screen runs")
    last = max(runs)
    for b in range(1, last + 1):
        if len(runs.get(b, [])) != 1:
            raise Refused(f"batch {b}: expected exactly one screen run, found {len(runs.get(b, []))}")
    rows, per_run, decision_notes = [], [], set()
    for b in range(1, last + 1):
        d = runs[b][0]
        if not _verified(V, d):
            raise Refused(f"batch {b}: run folder does not verify")
        m = json.load(open(os.path.join(d, "run_manifest.json")))
        want_outcome = "STOP_N_TARGET_REACHED" if b == last else "COMPLETED_BATCH"
        want_version = "p2_screen/1.0" if b == 1 else "p2_screen/1.1"
        if m.get("outcome") != want_outcome or m.get("version") != want_version or m.get("batch") != b or m.get("mode") != "screen":
            raise Refused(f"batch {b}: outcome {m.get('outcome')} / version {m.get('version')} not as required ({want_outcome}, {want_version})")
        if m["checks"]["protocol"]["sha256"] != psha:
            raise Refused(f"batch {b}: run used another protocol")
        if "decision_note" in m.get("checks", {}):
            decision_notes.add(m["checks"]["decision_note"]["sha256"])
        start = (b - 1) * bs
        want_ids = order[start:start + min(bs, pool - start)]
        with open(os.path.join(d, "subject_status.csv"), newline="") as f:
            rr = list(csv.DictReader(f))
        if [r["subject_id"] for r in rr] != want_ids:
            raise Refused(f"batch {b}: status rows do not match the screening order")
        for r in rr:
            rows.append({"batch": b, "screening_position": int(r["screening_position"]), "subject_id": r["subject_id"],
                         "status_at_screening": r["status"], "final_status": r["status"], "eligibility_state": r["eligibility_state"],
                         "allocation_state": r["allocation_state"], "n_eligible_windows": r.get("n_eligible_windows", ""),
                         "file_sha256": r.get("file_sha256", ""), "source_run": os.path.basename(d), "reassessed_by": ""})
        per_run.append({"batch": b, "run": os.path.basename(d), "manifest_sha256": V.sha_file(os.path.join(d, "run_manifest.json")),
                        "version": m["version"], "outcome": m["outcome"], "code_sha256": m.get("code_sha256")})
    later = [os.path.basename(x) for x in glob.glob(os.path.join(a.runs_root, "p2_screen_b*_screen_*"))
             if int(re.match(r"p2_screen_b(\d+)_", os.path.basename(x)).group(1)) > last]
    if later:
        raise Refused(f"screen runs exist after the stopping batch: {later}")
    if len(decision_notes) > 1:
        raise Refused("v1.1 runs used different decision notes")
    # ---- batch-1 re-assessment (D-S1)
    reas = sorted(glob.glob(os.path.join(a.runs_root, "p2_reassess_b01_*")))
    if len(reas) > 1:
        raise Refused("more than one re-assessment folder")
    b1_manifest_sha = V.sha_file(os.path.join(runs[1][0], "run_manifest.json"))
    reas_info = []
    for d in reas:
        if not _verified(V, d):
            raise Refused("re-assessment folder does not verify")
        m = json.load(open(os.path.join(d, "run_manifest.json")))
        if m.get("source_run_manifest_sha256") != b1_manifest_sha:
            raise Refused("re-assessment refers to another batch-1 run")
        if not _verified(V, m["inspection"]):
            raise Refused("inspection folder of the re-assessment does not verify")
        if m.get("decision_note", {}).get("sha256") not in decision_notes | {None}:
            raise Refused("re-assessment used a different decision note than the v1.1 runs")
        by_id = {r["subject_id"]: r for r in rows if r["batch"] == 1}
        with open(os.path.join(d, "reassessment.csv"), newline="") as f:
            for t in csv.DictReader(f):
                r = by_id.get(t["subject_id"])
                if r is None or r["status_at_screening"] != t["status_at_screening"]:
                    raise Refused("re-assessment row does not match batch 1")
                if t["rule"] == "D-S1":
                    r.update(final_status=t["status_after_reassessment"], eligibility_state=t["eligibility_state_after"],
                             allocation_state=t["allocation_state_after"], reassessed_by=os.path.basename(d))
        reas_info.append({"folder": os.path.basename(d), "manifest_sha256": V.sha_file(os.path.join(d, "run_manifest.json")),
                          "inspection": os.path.basename(m["inspection"]), "n_reassessed": m.get("n_reassessed_D_S1")})
    # ---- selection rule: SELECTED = first N_target ELIGIBLE in screening order
    rows.sort(key=lambda r: r["screening_position"])
    elig = [r for r in rows if r["eligibility_state"] == "ELIGIBLE"]
    sel = [r for r in rows if r["allocation_state"] == "SELECTED"]
    if len(sel) != n_target or [r["subject_id"] for r in sel] != [r["subject_id"] for r in elig[:n_target]]:
        raise Refused(f"SELECTED subjects ({len(sel)}) are not the first {n_target} eligible in screening order")
    if any(r["allocation_state"] == "SELECTED" and r["eligibility_state"] != "ELIGIBLE" for r in rows):
        raise Refused("a SELECTED subject is not ELIGIBLE")
    reserve, pilots = set(lists["reserve_ids.txt"]), set(lists["pilots.txt"])
    if {r["subject_id"] for r in sel} & (reserve | pilots):
        raise Refused("a selected subject is in the reserve or a pilot")
    # ---- access audit
    audit_res, audit_rc = AA.audit(a.allocation_dir, a.recordings_dir, a.runs_root)
    if audit_rc != 0:
        raise Refused("access audit not clean")
    return rows, sel, per_run, reas_info, audit_res, chk, decision_notes, last, bs, pool


def flow(rows, last):
    out = []
    for b in list(range(1, last + 1)) + ["total"]:
        rr = rows if b == "total" else [r for r in rows if r["batch"] == b]
        c = {k: 0 for k in CATS}
        for r in rr:
            k = "UNRESOLVED" if r["eligibility_state"] == "UNRESOLVED" else r["final_status"]
            c[k] = c.get(k, 0) + 1
        out.append({"batch": b, "positions": len(rr), **c, "SELECTED": sum(r["allocation_state"] == "SELECTED" for r in rr)})
    return out


def record_md(m, fl, audit_res):
    t = fl[-1]
    L = ["# Phase-2 screening completion record (DRAFT, to be reviewed and signed by the PI)", "",
         "```", f"generated: {m['created_utc']} by {VERSION} (opens no recording; reads no label or outcome)",
         f"frozen protocol: {m['protocol_sha256']}", f"selected cohort file: selected_cohort.txt  SHA-256 {m['selected_cohort_sha256']}",
         "```", "", "## 1. Outcome", "",
         f"Screening stopped under the frozen rule when N_target = {m['N_target']} eligible subjects were selected, in batch {m['stopping_batch']}.",
         f"Positions used: {m['positions_used']} of {m['screening_pool']} (batches 1-{m['stopping_batch']}). "
         f"Batches after {m['stopping_batch']}, the 500-position reserve and the 5 pilots were not opened.", "",
         "| Category | Subjects |", "|---|---|"]
    for k in CATS + ["SELECTED"]:
        L.append(f"| {k} | {t[k]} |")
    assessed = t["positions"] - t["NOT_ASSESSED"]
    L += ["", f"Assessed: {assessed}; eligibility rate {t['ELIGIBLE']}/{assessed} = {t['ELIGIBLE'] / assessed:.1%} "
          "(planning assumption 84.8%, conservative 74.8%, break-even 52.0%).", "",
          "## 2. Per-batch flow", "", "| " + " | ".join(fl[0].keys()) + " |", "|" + "---|" * len(fl[0])]
    for r in fl:
        L.append("| " + " | ".join(str(v) for v in r.values()) + " |")
    L += ["", "## 3. Evidence", "", "| Item | Value |", "|---|---|"]
    for r in m["screen_runs"]:
        L.append(f"| batch {r['batch']} run | `{r['run']}` ({r['version']}, {r['outcome']}), manifest `{r['manifest_sha256'][:16]}…` |")
    for r in m["reassessments"]:
        L.append(f"| D-S1 re-assessment | `{r['folder']}` from inspection `{r['inspection']}` ({r['n_reassessed']} subject) |")
    L += [f"| decision note (D-S1, D-S2, D-S3) | `{', '.join(m['decision_note_sha256']) or 'n/a'}` |",
          f"| access audit | since {audit_res['since_utc']}: accessed {sum(audit_res['accessed_since_by_category'].values())} files, "
          f"all opened by screening/inspection; categories {sorted(audit_res['accessed_since_by_category'])}; modified: {audit_res['modified_since_by_category'] or 'none'} |",
          "", "## 4. Events to note (wording for the PI)", "",
          "- Batch 1: one recording failed in the loader (`UNRESOLVED_TECHNICAL`); inspection showed a single-window MATLAB v7.3 layout; "
          "re-assessed under D-S1 as `INELIGIBLE_SINGLE_WINDOW`. Batch-1 outputs unchanged; the re-assessment folder is the record.",
          "- After batch 5 the per-run access-time check stopped the loop on 3 batch-4 files read in the last second of batch 4 "
          "(back-to-back runs). The access audit showed no file outside the screened batches was read; the check was replaced from batch 6.",
          "- The eligibility rate was below the planning assumption; the target was reached inside the screening pool without the reserve.",
          "", "## 5. Sign-off", "", "Principal investigator: `______` Date: `__.__.2026`", ""]
    return "\n".join(L)


def main(argv=None):
    V = _load("p2_screen_v1_1.py", "p2_screen_v1_1", EXPECTED_V11_SHA256)
    AA = _load("p2_access_audit.py", "p2_access_audit", EXPECTED_AUDIT_SHA256)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--protocol", "--allocation-dir", "--recordings-dir", "--runs-root", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        rows, sel, per_run, reas_info, audit_res, chk, notes, last, bs, pool = build(a, V, AA)
    except (Refused, SystemExit) as e:
        print(f"REFUSED: {e}")
        return 2
    out = os.path.join(os.path.realpath(a.out_root),
                       f"p2_cohort_record_{V.dt.datetime.now(V.dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "selected_cohort.txt"), "x", newline="\n") as f:
        f.write("\n".join(r["subject_id"] for r in sel) + "\n")
    cols = list(rows[0].keys())
    with open(os.path.join(out, "final_status.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    fl = flow(rows, last)
    with open(os.path.join(out, "screening_flow.csv"), "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fl[0].keys()))
        w.writeheader()
        w.writerows(fl)
    with open(os.path.join(out, "access_audit.json"), "x") as f:
        json.dump(audit_res, f, indent=2)
    m = {"version": VERSION, "created_utc": V.utc(), "recordings_opened": 0, "protocol_sha256": chk["protocol_sha256"],
         "N_target": chk["N_target"], "stopping_batch": last, "batch_size": bs, "screening_pool": pool,
         "positions_used": len(rows), "selected_cohort_sha256": V.sha_file(os.path.join(out, "selected_cohort.txt")),
         "selected_cohort_list_sha256_canonical": V.list_sha([r["subject_id"] for r in sel]),
         "screen_runs": per_run, "reassessments": reas_info, "decision_note_sha256": sorted(notes),
         "flow_total": fl[-1], "tool_sha256": {"p2_cohort_record.py": V.sha_file(os.path.abspath(__file__)),
                                               "p2_screen_v1_1.py": EXPECTED_V11_SHA256, "p2_access_audit.py": EXPECTED_AUDIT_SHA256},
         "outcome": "RECORD_WRITTEN", "exit_code": 0}
    with open(os.path.join(out, "P2_SCREENING_COMPLETION_RECORD_DRAFT.md"), "x") as f:
        f.write(record_md(m, fl, audit_res))
    V.finalize(out, m)
    print(json.dumps({"outcome": "RECORD_WRITTEN", "N_selected": len(sel), "selected_cohort_sha256": m["selected_cohort_sha256"],
                      "stopping_batch": last, "positions_used": len(rows), "flow_total": fl[-1],
                      "access_audit_unexpected": len(audit_res["unexpected"])}, indent=2))
    print("Run folder:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
