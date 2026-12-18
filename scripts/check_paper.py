"""Read-only checks of selected reported values and optional training export provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import yaml
from scripts.figures import table, ROOT
from scripts.paper_figures import one


def check_tables(runs):
    p1 = table(runs / "sweep/summary_macro.csv", 144, ["target", "mode", "cid"])
    p2 = table(one(runs, "p2_execution", "hypotheses.csv"), 458, ["target", "param"])
    p3 = table(one(runs, "p3_analysis", "hypotheses.csv"), 290, ["id"])
    joint = table(one(runs, "p3ar_analysis", "ladder.csv"), 458, ["target", "mode", "step"])
    errors = []

    def check(label, actual, expected, digits=3):
        ok = abs(actual - expected) <= 0.5000001 * 10**(-digits)
        print("PASS" if ok else "CHECK", label, f"{actual:.{digits}f}", "expected", expected)
        if not ok:
            errors.append(label)

    def number(frame, field, **keys):
        for key, value in keys.items():
            frame = frame[frame[key] == value]
        if len(frame) != 1:
            raise ValueError(f"Expected a single row for {keys}")
        return float(frame[field].iloc[0])

    for target, clean, step3, step6 in [
        ("SBP", 12.58, .753, .949), ("DBP", 8.07, .899, 1.047)
    ]:
        check("Phase 1 clean " + target, number(p1, "mae", target=target, mode="cf", cid="clean"), clean, 2)
        check("3A-R step 3 upper " + target, number(joint, "delta_hi", target=target, mode="cf", step=3), step3)
        check("3A-R step 6 mean " + target, number(joint, "delta_mae", target=target, mode="cf", step=6), step6)
    if len(p2) != 12 or not p2["mode"].isin(["cf", "calibration_free"]).all():
        raise ValueError("Unexpected Phase 2 hypothesis table")
    check("Phase 2 upper bounds below margin", int((p2.ci95_hi < 1).sum()), 12, 0)
    check("Phase 2 DBP 10 dB upper", number(p2, "ci95_hi", target="DBP", param="snr_db", level=10), .909)
    check("3B A1 upper", number(p3, "ci95_hi", id="A1", mode="cf"), 1.025)
    check("3B A2 upper", number(p3, "ci95_hi", id="A2", mode="cf"), .731)
    check("3B C10 upper bounds below margin",
          sum(number(p3, "ci95_hi", id=f"C{i}", mode="cal") < 1 for i in range(1,11)), 10, 0)
    check("3B C7 Pearson change", number(p3, "delta_pearson", id="C7", mode="cal"), -.0225, 4)
    return not errors


def inspect_training(path):
    records = yaml.safe_load((ROOT/"pulsedb_afe/config/reference.yaml").read_text())["model_record"]
    with zipfile.ZipFile(path) as archive:
        def entry(name, limit):
            matches = [z for z in archive.infolist() if Path(z.filename).name == name]
            if len(matches) != 1 or matches[0].file_size > limit:
                raise ValueError(f"Expected one size-bounded {name}")
            return matches[0]
        for target in ("sbp", "dbp"):
            name = f"pulsedb_ppgonly_resnet18_{target}.pt"
            with archive.open(entry(name, 100_000_000)) as stream:
                digest = hashlib.sha256(stream.read()).hexdigest()
            if digest != records["sha256_"+target]:
                raise ValueError(f"{target} export hash mismatch")
        print("Both archived checkpoint hashes match.")
        cfg = json.loads(archive.read(entry("train_config.json", 1_000_000)))
        variant = "undetermined"
        if {"n_gpus", "deadline_epoch", "lr"} <= cfg.keys():
            variant = "v3 (Kaggle revision (2) or identical code)"
        elif "learning_rate" in cfg and "device" in cfg:
            variant = {2:"v1", 0:"v2 (Kaggle revision (1))"}.get(cfg.get("num_workers"), variant)
        print("Compatible export format", variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--training-zip", type=Path)
    args = parser.parse_args()
    passed = check_tables(args.runs)
    if args.training_zip:
        inspect_training(args.training_zip)
    raise SystemExit(0 if passed else 1)
