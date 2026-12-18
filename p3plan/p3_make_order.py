#!/usr/bin/env python3
"""P3 screening order (P3-ORDER-01 v1.0). Builds the Phase-3 screening order from the signed Phase-2 allocation lists.

Reads ONLY three text files of the frozen Phase-2 allocation (reserve_ids.txt, screening_order.txt, pilots.txt), each
checked against its SHA-256 in the frozen Phase-2 protocol. Never opens a recording or a recording directory.
Prints and records counts and hashes only, never an identifier.

Pool (PI decisions D-16, D-17):  the 500 reserve identifiers  +  positions 801-880 of the Phase-2 screening order
(batches 17-18, never opened)  =  580.  Excluded: positions 1-800 (screened in Phase 2) and the 5 pilots.

Method, as Phase 2 (p2_allocate v1.1): ids must match ^p\\d{6}$; sort ascending; draw one uint64 key per id from
PCG64(seed).random_raw; stable argsort.  Default seed 20261210 (D-17); seeds already used by the study are refused.

Output: a new folder <out-root>/p3_screening_order_<UTC>_<8 hex> holding p3_screening_order.txt (one id per line),
p3_order_manifest.json and SHA256SUMS; files are opened with mode "x", so nothing is ever overwritten."""
import argparse, datetime as dt, hashlib, json, os, re, secrets, sys
import numpy as np

VERSION = "p3_make_order/1.0"
ID_RE = re.compile(r"^p\d{6}$")
EXPECTED = {  # frozen Phase-2 protocol, allocation.hashes (p2_protocol_FROZEN.yaml 964f537d...)
    "reserve_ids.txt": "33cec8358aeae6241fc4c3e8c387ad6310180a67bc5d096e1c3cb954eb0c835f",
    "screening_order.txt": "e9abad346f1602351b571eb5ddb6375d2c42916a30421580dbaf59266a598bb7",
    "pilots.txt": "fca2b0ef8aeb12f6be13ae5cfdb59aa9a2b99aab8ddb8881309e8b9a03aa9303",
}
N_RESERVE, N_SCREENING, N_PILOTS, N_SCREENED_P2 = 500, 880, 5, 800
DEFAULT_SEED = 20261210
# seeds already used: bootstrap/noise base 20261014 (+0..4), allocation 20261116, planning 20261124,
# Phase-3 noise base 20261201 (+0..4)
USED_SEEDS = set(range(20261014, 20261019)) | {20261116, 20261124} | set(range(20261201, 20261206))
BATCH = 50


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


def normalise(ids, name):
    out = [str(x).strip() for x in ids]
    bad = sum(1 for s in out if not ID_RE.match(s))
    if bad:
        raise ValueError(f"{name}: {bad} entries do not match {ID_RE.pattern}")
    if len(set(out)) != len(out):
        raise ValueError(f"{name}: duplicate identifiers")
    return out


def make_order(reserve, screening, pilots, seed=DEFAULT_SEED, n_screened=N_SCREENED_P2):
    """Pure function: no file access. Returns the order and the checks; raises on any violation."""
    if seed in USED_SEEDS:
        raise ValueError(f"seed {seed} is already used by the study")
    reserve, screening, pilots = (normalise(reserve, "reserve"), normalise(screening, "screening"),
                                  normalise(pilots, "pilots"))
    screened, unscreened = screening[:n_screened], screening[n_screened:]
    s_res, s_scr, s_pil = set(reserve), set(screening), set(pilots)
    pool = sorted(s_res | set(unscreened))
    keys = np.random.Generator(np.random.PCG64(seed)).bit_generator.random_raw(len(pool))
    order = [pool[i] for i in np.argsort(keys, kind="stable")]
    # independence of input order: same result from reversed inputs
    pool_b = sorted(set(reversed(reserve)) | set(reversed(unscreened)))
    keys_b = np.random.Generator(np.random.PCG64(seed)).bit_generator.random_raw(len(pool_b))
    order_b = [pool_b[i] for i in np.argsort(keys_b, kind="stable")]
    checks = {
        "reserve_screening_disjoint": not (s_res & s_scr),
        "pilots_excluded_from_pool": not (s_pil & set(pool)),
        "phase2_screened_excluded_from_pool": not (set(screened) & set(pool)),
        "pool_equals_reserve_plus_unscreened": len(pool) == len(reserve) + len(unscreened),
        "order_is_permutation_of_pool": sorted(order) == pool,
        "deterministic_and_input_order_independent": order == order_b,
    }
    if not all(checks.values()):
        raise ValueError("self-check failed: " + ", ".join(k for k, v in checks.items() if not v))
    n_batches = -(-len(order) // BATCH)
    return {"order": order, "pool_sorted": pool, "checks": checks,
            "counts": {"reserve": len(reserve), "phase2_screening_order": len(screening), "pilots": len(pilots),
                       "phase2_screened_excluded": len(screened), "phase2_unscreened_included": len(unscreened),
                       "pool": len(pool), "batches_of_50": n_batches, "last_batch_size": len(order) - BATCH * (n_batches - 1)},
            "seed": seed, "numpy_version": np.__version__, "generator": "PCG64.random_raw(uint64) stable argsort over ids sorted ascending"}


def read_list(path, expected_sha):
    if os.path.isdir(path) or path.lower().endswith(".mat"):
        raise SystemExit("REFUSED: reads only the allocation text lists, never a recording or a recording directory")
    got = sha256_file(path)
    if got != expected_sha:
        raise SystemExit(f"REFUSED: SHA-256 of {os.path.basename(path)} differs from the frozen Phase-2 protocol")
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alloc-dir", required=True, help="the signed Phase-2 allocation folder (p2_allocation_execute_...)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args(argv)
    lists = {n: read_list(os.path.join(a.alloc_dir, n), EXPECTED[n]) for n in EXPECTED}
    if [len(lists["reserve_ids.txt"]), len(lists["screening_order.txt"]), len(lists["pilots.txt"])] != [N_RESERVE, N_SCREENING, N_PILOTS]:
        raise SystemExit("STOP: list sizes differ from 500 / 880 / 5")
    try:
        r = make_order(lists["reserve_ids.txt"], lists["screening_order.txt"], lists["pilots.txt"], a.seed)
    except ValueError as e:
        raise SystemExit(f"STOP: {e}")
    if r["counts"]["pool"] != N_RESERVE + N_SCREENING - N_SCREENED_P2:
        raise SystemExit("STOP: pool size is not 580")
    out = os.path.join(a.out_root, f"p3_screening_order_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(a.out_root, exist_ok=True)
    os.mkdir(out)  # fails if it exists
    with open(os.path.join(out, "p3_screening_order.txt"), "x", encoding="utf-8", newline="\n") as f:
        f.write(render(r["order"]))
    meta = {"version": VERSION, "script_sha256": sha256_file(os.path.abspath(__file__)),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_accessed": 0,
            "inputs_sha256": {n: EXPECTED[n] for n in EXPECTED}, "alloc_dir": os.path.abspath(a.alloc_dir),
            "seed": r["seed"], "numpy_version": r["numpy_version"], "generator": r["generator"],
            "counts": r["counts"], "checks": r["checks"],
            "pool_sorted_sha256": list_sha256(r["pool_sorted"]),
            "p3_screening_order_sha256": sha256_file(os.path.join(out, "p3_screening_order.txt"))}
    with open(os.path.join(out, "p3_order_manifest.json"), "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(out, "SHA256SUMS"), "x", encoding="utf-8") as f:
        for n in ("p3_screening_order.txt", "p3_order_manifest.json"):
            f.write(f"{sha256_file(os.path.join(out, n))}  {n}\n")
    print(json.dumps(meta, indent=2))
    print("Output:", out)
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
