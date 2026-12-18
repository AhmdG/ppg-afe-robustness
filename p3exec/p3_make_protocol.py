#!/usr/bin/env python3
"""P3-PROTOCOL-01 v1.0: generate p3_protocol_FROZEN.yaml from Specification v3.0, and cross-check it field by field.

The YAML is the protocol file that the UNCHANGED Phase-2 RecordingGate (p2plan/p2_guard.py) requires: it must contain a
line `status: FROZEN` and its SHA-256 must equal the freeze record (F3B). The gate checks only those two things, so the
field-by-field cross-check below is the guarantee that the YAML says what Specification v3.0 says. Its report goes into F3B.

  generate   imports the spec (its own `check` conditions must hold: no consistency error, no open decision, no unknown,
             filter chain verified), builds the protocol mapping from the spec's values (nothing typed here), writes
             it with a fixed, dependency-free emitter (byte-identical on any machine), parses it back and cross-checks.
  crosscheck re-builds the mapping from the spec and compares it, leaf by leaf, with an existing YAML file.

Every run writes a new folder with run_manifest.json and SHA-256 of all outputs. Opens no recording; reads no ID list.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import re
import secrets
from pathlib import Path

VERSION = "P3-PROTOCOL-01 v1.0"
YAML_NAME = "p3_protocol_FROZEN.yaml"
PHASE2_OUTCOME_CATEGORIES = {   # exactly as the frozen Phase-2 protocol, hypotheses.outcome_categories
    "confirmed": "upper95 < +1.0 mmHg",
    "inconclusive": "interval crosses +1.0 mmHg",
    "evidence_against_preservation": "whole interval >= +1.0 mmHg",
}


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_spec(path: str):
    p = Path(path).resolve()
    s = importlib.util.spec_from_file_location("afe_bp_specification_v3_0", p)
    m = importlib.util.module_from_spec(s)
    sys.modules[s.name] = m
    s.loader.exec_module(m)
    return m, sha_file(p)


def norm(x):
    """Tuples -> lists, recursively (YAML has no tuples)."""
    if isinstance(x, dict):
        return {str(k): norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    return x


def build(S, spec_sha: str) -> dict:
    """The protocol mapping, taken from the spec's own objects only."""
    d17 = S.DECISIONS_OPEN_3B["D-17"]
    d11 = S.DECISIONS_OPEN_3B["D-11"]
    proto = {
        "protocol": "phase3_stage3b_confirmatory",
        "version": 1,
        "status": "FROZEN",
        "governing_contract": {"file": "afe_bp_specification_v3_0.py", "sha256": spec_sha, "spec_version": S.SPEC_VERSION},
        "specification_v2_sha256": S.V2_SHA256,
        "phase2_record_chain": S.PHASE2_RECORD_CHAIN,
        "errata": S.ERRATA,
        "decisions": {**S.DECISIONS_SETTLED, **S.DECISIONS_OPEN_3B, **S.DECISIONS_OPEN_3A},
        "cohort": S.COHORT_3B,
        "allocation": {
            "scheme": d17["scheme"], "seed": d17["seed"], "numpy_version": d17["numpy_version"],
            "tool": d17["tool"], "tool_sha256": d17["tool_sha256"], "run": d17["run"],
            "hashes": {"p3_screening_order_sha256": d17["file_sha256"], "pool_sorted_sha256": d17["pool_sorted_sha256"],
                       "phase2_reserve_ids_sha256": d17["inputs_sha256"]["phase2_reserve_ids"],
                       "phase2_screening_order_sha256": d17["inputs_sha256"]["phase2_screening_order"],
                       "phase2_pilots_sha256": d17["inputs_sha256"]["phase2_pilots"]},
            "counts": d17["counts"],
        },
        "gate": {**S.GATE_MAPPING_3B, "protected_set_size": 805, "phase2_protected_positions": [1, 800], "n_pilots": 5},
        "eligibility": S.ELIGIBILITY_3B,
        "selection": {"N_target": S.COHORT_3B["N_target"], "pool": S.COHORT_3B["pool_size"],
                      "screening_batch_size": S.COHORT_3B["batches"]["size"], "n_batches": S.COHORT_3B["batches"]["n"],
                      "last_batch_size": S.COHORT_3B["batches"]["last"],
                      "subject_minimum_eligible_windows": S.ELIGIBILITY_3B["subject_minimum_eligible_windows"],
                      "maximum_unresolved_fraction": S.ELIGIBILITY_3B["maximum_unresolved_fraction"],
                      "stopping_rule": S.COHORT_3B["stop_rule"], "phase3_reserve": S.COHORT_3B["phase3_reserve"]},
        "study_overrides": S.STUDY_OVERRIDES_3B,
        "conditions": S.CONDITIONS_3B,
        "modes": S.MODES,
        "hypotheses": {"rule": S.HYPOTHESIS_RULE, "margin_mmHg": S.MARGIN_MMHG,
                       "families": {k: {"claim": v["claim"], "cells": v["cells"]} for k, v in S.FAMILIES_3B.items()},
                       "family_claim_rule": S.FAMILY_CLAIM_RULE, "multiplicity": S.MULTIPLICITY,
                       "outcome_categories": PHASE2_OUTCOME_CATEGORIES,
                       "c10_subset_rationale": S.FAMILIES_3B["C10"]["subset_rationale"]},
        "descriptive": S.DESCRIPTIVE_3B,
        "reported_for_every_cell": S.REPORTED_FOR_EVERY_CELL,
        "bootstrap": {"repetitions": 2000, "seed": d11["bootstrap_seed"], "interval": "percentile_95", "unit": "subject",
                      "paired": True},
        "noise": {"seed_base": d11["noise_seed_base"], "repetitions": 5, "seed_mode": "spec_literal"},
        "seeds_in_use": S.SEEDS_IN_USE,
        "second_order_filter": {"registry": S.UNKNOWNS_3B["S4_registry_key"], "definition": S.UNKNOWNS_3B["S4_filter_definition"],
                                "chain_sha256": S.FILTER_CHAIN_SHA256, "sos_reference": S.S4_SOS_REFERENCE},
        "planning": S.PLANNING,
    }
    return norm(proto)


# ------------------------------------------------------------------ fixed YAML emitter (no PyYAML dependency for writing)
_PLAIN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_YAML11_WORDS = {"y", "n", "yes", "no", "true", "false", "on", "off", "null"}
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("non-finite float in protocol")
        r = repr(v)
        if "e" in r or "E" in r:
            mant, exp = r.lower().split("e")
            if "." not in mant:
                mant += ".0"
            r = f"{mant}e{exp}"
        elif "." not in r:
            r += ".0"
        return r
    if isinstance(v, str):
        if _PLAIN.match(v) and v.lower() not in _YAML11_WORDS:
            return v
        return json.dumps(v, ensure_ascii=True)
    raise TypeError(f"unsupported type {type(v).__name__}")


def _key(k: str) -> str:
    return k if (_KEY.match(k) and k.lower() not in _YAML11_WORDS) else json.dumps(k, ensure_ascii=True)


def emit(obj, indent=0) -> list[str]:
    pad = "  " * indent
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                out.append(f"{pad}{_key(k)}:")
                out += emit(v, indent + 1)
            elif isinstance(v, dict):
                out.append(f"{pad}{_key(k)}: {{}}")
            elif isinstance(v, list):
                out.append(f"{pad}{_key(k)}: []")
            else:
                out.append(f"{pad}{_key(k)}: {_scalar(v)}")
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)) and v:
                sub = emit(v, indent + 1)
                out.append(f"{pad}- {sub[0].lstrip()}")
                out += sub[1:]
            elif isinstance(v, dict):
                out.append(f"{pad}- {{}}")
            elif isinstance(v, list):
                out.append(f"{pad}- []")
            else:
                out.append(f"{pad}- {_scalar(v)}")
    return out


def render(proto: dict) -> str:
    head = ["# Phase-3 Stage-3B protocol, generated by P3-PROTOCOL-01 v1.0 from Specification v3.0. Do not edit by hand:",
            "# regenerate from the spec; the field-by-field cross-check is part of the freeze (F3B)."]
    return "\n".join(head + emit(proto)) + "\n"


# ------------------------------------------------------------------ cross-check
def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        if not x:
            yield path, []
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def crosscheck(expected: dict, yaml_text: str) -> tuple[list[str], int]:
    import yaml
    got = norm(yaml.safe_load(yaml_text))
    lines, bad = [], 0
    e, g = dict(leaves(expected)), dict(leaves(got))
    for p in sorted(set(e) | set(g)):
        if p not in g:
            lines.append(f"MISSING  {p}"); bad += 1
        elif p not in e:
            lines.append(f"EXTRA    {p}"); bad += 1
        elif type(e[p]) is not type(g[p]) or e[p] != g[p]:
            lines.append(f"DIFFER   {p}: spec {e[p]!r} / yaml {g[p]!r}"); bad += 1
        else:
            lines.append(f"ok       {p}")
    if not re.search(r"^status:\s*FROZEN\s*$", yaml_text, re.M):
        lines.append("FAIL     no `status: FROZEN` line (RecordingGate would refuse)"); bad += 1
    return lines, bad


def new_out(root: str, step: str) -> Path:
    r = Path(root)
    r.mkdir(parents=True, exist_ok=True)
    d = r / f"p3_{step}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}"
    d.mkdir(exist_ok=False)
    return d


def manifest(d: Path, step: str, inputs: dict, extra: dict):
    m = {"version": VERSION, "step": step, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "tool_sha256": sha_file(Path(__file__).resolve()), "recordings_opened": 0, "id_lists_read": 0,
         "inputs_sha256": inputs, **extra,
         "outputs_sha256": {p.name: sha_file(p) for p in sorted(d.iterdir()) if p.is_file()}}
    with open(d / "run_manifest.json", "x") as f:
        json.dump(m, f, indent=2)
    print(f"written: {d}\nrun_manifest.json sha256: {sha_file(d / 'run_manifest.json')}")


def spec_freezable(S, v2_path, pkg_root) -> list[str]:
    v2 = S.load_v2(v2_path)
    probs = list(S.consistency(v2))
    probs += [f"open decision {k}" for k, v in S.DECISIONS_OPEN_3B.items() if v is None]
    probs += [f"unknown {k}" for k, v in S.UNKNOWNS_3B.items() if v is None]
    probs += S.filter_chain(pkg_root)[1]
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    for k in ("--spec", "--v2", "--pkg-root", "--out-root"):
        g.add_argument(k, required=True)
    c = sub.add_parser("crosscheck")
    for k in ("--spec", "--protocol", "--out-root"):
        c.add_argument(k, required=True)
    a = ap.parse_args(argv)
    S, spec_sha = load_spec(a.spec)
    expected = build(S, spec_sha)
    if a.cmd == "generate":
        probs = spec_freezable(S, a.v2, a.pkg_root)
        if probs:
            print("REFUSED: the spec is not freezable for Stage 3B: " + "; ".join(probs))
            return 2
        text = render(expected)
        lines, bad = crosscheck(expected, text)
        d = new_out(a.out_root, "protocol")
        (d / YAML_NAME).open("x", newline="\n").write(text)
        (d / "crosscheck.txt").open("x", newline="\n").write("\n".join(lines) + "\n")
        n = len(lines)
        print(f"protocol {YAML_NAME}: sha256 {sha_file(d / YAML_NAME)}")
        print(f"cross-check: {n - bad} of {n} fields ok, {bad} problem(s)")
        manifest(d, "generate", {"spec": spec_sha, "v2": S.V2_SHA256}, {"crosscheck_fields": n, "crosscheck_problems": bad,
                                                                         "protocol_sha256": sha_file(d / YAML_NAME)})
        return 0 if bad == 0 else 2
    text = Path(a.protocol).read_text(encoding="utf-8")
    lines, bad = crosscheck(expected, text)
    d = new_out(a.out_root, "protocol_crosscheck")
    (d / "crosscheck.txt").open("x", newline="\n").write("\n".join(lines) + "\n")
    n = len(lines)
    print(f"protocol sha256 {sha_file(a.protocol)}; cross-check against spec {spec_sha[:8]}...: {n - bad} of {n} fields ok, {bad} problem(s)")
    manifest(d, "crosscheck", {"spec": spec_sha, "protocol": sha_file(a.protocol)}, {"crosscheck_fields": n, "crosscheck_problems": bad})
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
