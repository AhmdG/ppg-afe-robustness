#!/usr/bin/env python3
"""P2 access audit (read-only, v1.0). Replaces the per-run `atime-check` as the between-batch read evidence.

Why: `atime-check` attributes every access after (run start - 1 s) to the run. When runs follow each other within a
second (the batch loop), the last reads of the previous batch fall into that window: batch 5 flagged 3 batch-4 files
(2026-11-19). This audit instead checks the whole screening period against ALL screening activity:

  since = start of the first screen run under --runs-root
  opened = union of files read by every screen run (rows with file_sha256) and every inspection run (inspection.json)
  every candidate file with access time >= since must be in `opened`        (no other file was read)
  no candidate file may have mtime or ctime >= since                         (no file was modified)
It also reports, by allocation category (PILOT / RESERVE / batchNN / NOT_IN_ALLOCATION), how many files were accessed.
Uses stat only (does not change access times); the three allocation lists are hash-checked; prints counts and
timestamps, never identifiers. Exit 0 = clean, 2 = anything else (returns to the PI).
"""
import sys

sys.dont_write_bytecode = True

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
from collections import Counter

LIST_SHA = {"reserve_ids.txt": "33cec8358aeae6241fc4c3e8c387ad6310180a67bc5d096e1c3cb954eb0c835f",
            "screening_order.txt": "e9abad346f1602351b571eb5ddb6375d2c42916a30421580dbaf59266a598bb7",
            "pilots.txt": "fca2b0ef8aeb12f6be13ae5cfdb59aa9a2b99aab8ddb8881309e8b9a03aa9303"}


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="milliseconds")


def audit(allocation_dir, recordings_dir, runs_root, list_sha=None):
    list_sha = LIST_SHA if list_sha is None else list_sha
    lists = {}
    for fn, h in list_sha.items():
        p = os.path.join(allocation_dir, fn)
        if _sha(p) != h:
            raise SystemExit(f"REFUSED: {fn} hash mismatch")
        lists[fn] = [l.strip() for l in open(p) if l.strip()]
    cat = {s: "batch%02d" % (i // 50 + 1) for i, s in enumerate(lists["screening_order.txt"])}
    cat.update({s: "RESERVE" for s in lists["reserve_ids.txt"]})
    cat.update({s: "PILOT" for s in lists["pilots.txt"]})
    runs = sorted(glob.glob(os.path.join(runs_root, "p2_screen_b*_screen_*")))
    if not runs:
        raise SystemExit("REFUSED: no screen run under --runs-root")
    starts, opened, per_run = [], set(), []
    for r in runs:
        m = json.load(open(os.path.join(r, "run_manifest.json")))
        starts.append(dt.datetime.fromisoformat(m["started_utc"]).timestamp())
        with open(os.path.join(r, "subject_status.csv"), newline="") as f:
            ids = {row["subject_id"] for row in csv.DictReader(f) if row.get("file_sha256")}
        opened |= ids
        per_run.append((m["batch"], m["started_utc"], m["finished_utc"], len(ids)))
    for r in sorted(glob.glob(os.path.join(runs_root, "p2_inspect_b*_*"))):
        p = os.path.join(r, "inspection.json")
        if os.path.isfile(p):
            opened |= {x["subject_id"] for x in json.load(open(p)) if x.get("subject_id")}
    since = min(starts)
    acc, mod, unexpected = Counter(), Counter(), []
    for n in os.listdir(recordings_dir):
        if not n.endswith(".mat"):
            continue
        st = os.stat(os.path.join(recordings_dir, n))
        sid = n[:-4]
        c = cat.get(sid, "NOT_IN_ALLOCATION")
        if st.st_atime >= since:
            acc[c] += 1
            if sid not in opened:
                unexpected.append(("READ_NOT_BY_SCREENING", c, _iso(st.st_atime)))
        if st.st_mtime >= since or st.st_ctime >= since:
            mod[c] += 1
            unexpected.append(("MODIFIED", c, _iso(st.st_mtime), _iso(st.st_ctime)))
    res = {"since_utc": _iso(since), "screen_runs": [{"batch": b, "started": s, "finished": f, "files_read": k} for b, s, f, k in per_run],
           "files_opened_by_screening_and_inspection": len(opened), "accessed_since_by_category": dict(sorted(acc.items())),
           "modified_since_by_category": dict(sorted(mod.items())), "unexpected": unexpected}
    return res, (0 if not unexpected else 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allocation-dir", required=True)
    ap.add_argument("--recordings-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    a = ap.parse_args(argv)
    res, rc = audit(a.allocation_dir, a.recordings_dir, a.runs_root)
    print(json.dumps(res, indent=2))
    print("ACCESS AUDIT OK" if rc == 0 else "ACCESS AUDIT: unexpected access or modification -> return to the PI")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
