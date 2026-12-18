#!/usr/bin/env python3
"""P2 deterministic cohort allocation (v1.1). Two commands:

  prepare  METADATA ONLY, allowed before the protocol freeze. Reads ONLY the candidate list (never a recording),
           derives the 500-position reserve and the 880 ordered screening positions, runs self-checks and writes the
           lists with their SHA-256 hashes (to be embedded in the protocol before it is frozen).
  execute  runs only under a FROZEN protocol (status FROZEN, SHA-256 equal to the freeze record) and must reproduce the
           allocation hashes embedded in that protocol; otherwise it stops.

Method (decisions D1, D9, D10): verify candidate-list SHA-256; ids must match the VitalDB pattern ^p\\d{6}$; remove the five
pilots; sort ids ascending; draw one uint64 key per id from PCG64(seed).random_raw (fixed by the PCG64 definition, so
independent of numpy's permutation implementation); stable argsort; first 500 = reserve; next 880 = ordered screening
pool in batches of 50."""
import argparse, datetime as dt, hashlib, json, os, re, secrets
import numpy as np

VERSION = "p2_allocate/1.1"
ID_RE = re.compile(r"^p\d{6}$")
EXPECTED_CANDIDATE_SHA = "bdcedba2c9d0104e11e1b14dbdd985b9f9dde98f534721368b282fe9fbd5a50a"
def _private_pilots():
    """Read the five exclusions in their protocol order from a local file."""
    path = os.environ.get("PPG_PILOTS_FILE")
    if not path:
        return ()
    with open(path, encoding="utf-8") as stream:
        values = tuple(line.strip() for line in stream if line.strip())
    if len(values) != 5 or len(set(values)) != 5 or not all(
        re.fullmatch(r"p[0-9]{6}", v) for v in values
    ):
        raise ValueError("Expected five distinct pilot identifiers")
    return values


PILOTS = _private_pilots()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def render(seq):
    return "\n".join(seq) + "\n"


def list_sha256(seq):
    return sha256_bytes(render(seq).encode("utf-8"))


def normalise(ids):
    out = []
    for x in ids:
        s = str(x).strip()
        if not ID_RE.match(s):
            raise ValueError(f"identifier {x!r} does not match the VitalDB pattern {ID_RE.pattern}")
        out.append(s)
    if len(set(out)) != len(out):
        raise ValueError("duplicate identifiers")
    return out


def allocate(ids, seed=20261116, reserve=500, batch=50, pilots=PILOTS):
    if len(pilots) != 5:
        raise ValueError("Set PPG_PILOTS_FILE to the private exclusions file")
    ids = normalise(ids)
    missing = [p for p in pilots if p not in ids]
    if missing:
        raise ValueError(f"pilot(s) not in the candidate list: {missing}")
    pool = sorted(set(ids) - set(pilots))
    keys = np.random.Generator(np.random.PCG64(seed)).bit_generator.random_raw(len(pool))
    order = [pool[i] for i in np.argsort(keys, kind="stable")]
    res, scr = order[:reserve], order[reserve:]
    return {"pool_size": len(pool), "pool_sorted": pool, "reserve": res, "screening": scr,
            "batches": [scr[i:i + batch] for i in range(0, len(scr), batch)], "order": order,
            "numpy_version": np.__version__, "seed": seed, "generator": "PCG64.random_raw(uint64) stable argsort",
            "pilots": list(pilots)}


def prepare(ids, seed=20261116, reserve=500, batch=50, pilots=PILOTS):
    """Allocation plus self-checks; touches no file."""
    a = allocate(ids, seed, reserve, batch, pilots)
    b = allocate(list(reversed(list(ids))), seed, reserve, batch, pilots)
    s_res, s_scr, s_pil = set(a["reserve"]), set(a["screening"]), set(pilots)
    flat = [x for bt in a["batches"] for x in bt]
    checks = {"deterministic_and_input_order_independent": a["order"] == b["order"],
              "pilots_excluded": not (s_pil & (s_res | s_scr)),
              "zero_overlap_reserve_screening": not (s_res & s_scr),
              "union_equals_pool": (s_res | s_scr) == set(a["pool_sorted"]) and len(s_res) + len(s_scr) == a["pool_size"],
              "sizes": [len(a["reserve"]), len(a["screening"]), a["pool_size"]],
              "batches": {"n": len(a["batches"]), "size_first": len(a["batches"][0]) if a["batches"] else 0, "size_last": len(a["batches"][-1]) if a["batches"] else 0},
              "batches_partition_screening": flat == a["screening"]}
    a["hashes"] = {"reserve_ids_sha256": list_sha256(a["reserve"]), "screening_order_sha256": list_sha256(a["screening"]),
                   "pilots_sha256": list_sha256(sorted(pilots)), "candidate_pool_sorted_sha256": list_sha256(a["pool_sorted"])}
    a["checks"] = checks
    return a


def read_candidates(path):
    if os.path.isdir(path) or path.lower().endswith(".mat"):
        raise SystemExit("REFUSED: allocation reads only the candidate list, never a recording or a recording directory")
    if sha256_file(path) != EXPECTED_CANDIDATE_SHA:
        raise SystemExit("REFUSED: candidate-list hash mismatch")
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]


def _write(out, name, seq):
    with open(os.path.join(out, name), "x", encoding="utf-8", newline="\n") as f:
        f.write(render(seq))


def _emit(a, out_root, tag, extra):
    out = os.path.join(out_root, f"p2_allocation_{tag}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    _write(out, "reserve_ids.txt", a["reserve"]); _write(out, "screening_order.txt", a["screening"]); _write(out, "pilots.txt", sorted(a["pilots"]))
    meta = {"version": VERSION, "mode": tag, "candidate_sha256": EXPECTED_CANDIDATE_SHA, "numpy_version": a["numpy_version"], "seed": a["seed"],
            "generator": a["generator"], "n_candidates": a["pool_size"] + len(a["pilots"]), "n_pool_after_pilots": a["pool_size"],
            "n_reserve": len(a["reserve"]), "n_screening": len(a["screening"]), "n_batches": len(a["batches"]), "hashes": a["hashes"],
            "checks": a["checks"], "file_sha256": {n: sha256_file(os.path.join(out, n)) for n in ("reserve_ids.txt", "screening_order.txt", "pilots.txt")},
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), **extra}
    with open(os.path.join(out, "p2_allocation_manifest.json"), "x") as f:
        json.dump(meta, f, indent=2)
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--candidates", required=True); p.add_argument("--out-root", required=True)
    p.add_argument("--seed", type=int, default=20261116)
    e = sub.add_parser("execute"); e.add_argument("--candidates", required=True); e.add_argument("--protocol", required=True)
    e.add_argument("--freeze-sha256", required=True); e.add_argument("--out-root", required=True); e.add_argument("--seed", type=int, default=20261116)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        r = prepare(read_candidates(a.candidates), a.seed)
        if not (r["checks"]["deterministic_and_input_order_independent"] and r["checks"]["zero_overlap_reserve_screening"] and r["checks"]["pilots_excluded"] and r["checks"]["union_equals_pool"]):
            raise SystemExit("STOP: allocation self-check failed")
        out, meta = _emit(r, a.out_root, "prepare", {"recordings_accessed": 0})
    else:
        import yaml
        ptxt = open(a.protocol, encoding="utf-8").read()
        if not re.search(r"^status:\s*FROZEN\s*$", ptxt, re.M):
            raise SystemExit("REFUSED: protocol status is not FROZEN")
        if sha256_file(a.protocol) != a.freeze_sha256:
            raise SystemExit("REFUSED: protocol hash differs from the freeze record")
        want = (yaml.safe_load(ptxt).get("allocation") or {}).get("hashes") or {}
        r = prepare(read_candidates(a.candidates), a.seed)
        for k in ("reserve_ids_sha256", "screening_order_sha256"):
            if want.get(k) != r["hashes"][k]:
                raise SystemExit(f"STOP: allocation hash {k} differs from the value embedded in the frozen protocol")
        out, meta = _emit(r, a.out_root, "execute", {"protocol_sha256": a.freeze_sha256, "recordings_accessed": 0})
    print(json.dumps(meta, indent=2)); print("Output:", out)
    return out


if __name__ == "__main__":
    main()
