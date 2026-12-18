#!/usr/bin/env python3
"""FAST PulseDB v2.0 VitalDB CalFree info extractor.

Reads ONLY `Subj_Name` and `Subj_SegIDX` from the .mat file, avoiding the
extremely expensive recursive traversal of all MATLAB v7.3 HDF5 fields.

Usage:
  python pulsedb_v2_make_file_list_FAST.py VitalDB_CalFree_Test_Info.mat
  python pulsedb_v2_make_file_list_FAST.py VitalDB_CalFree_Test_Info.mat \
      --segments-dir /path/to/PulseDB_Vital_selected

Outputs are compatible with PulseDB_v2_validate_local.py:
  pulsedb_v2_checklist/selected_segments.csv
  pulsedb_v2_checklist/required_subject_files.csv
  pulsedb_v2_checklist/download_filenames.txt
  pulsedb_v2_checklist/info_summary.json
  [optional] pulsedb_v2_checklist/missing_files.txt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat, whosmat

FIELDS = ("Subj_Name", "Subj_SegIDX")
NAME_RE = re.compile(r"^p\d{6}_1$", re.IGNORECASE)


def read_hdf5_info(path: Path, progress_every: int):
    start = time.monotonic()
    with h5py.File(path, "r") as hf:
        # Examine HDF5 group *metadata only*; never recurse through field values.
        groups = []
        def locate_group(node, level=0):
            if level > 3 or not isinstance(node, h5py.Group):
                return
            if set(FIELDS).issubset(node.keys()):
                groups.append(node)
                return
            for key in node.keys():
                if key == "#refs#":
                    continue
                child = node.get(key)
                if isinstance(child, h5py.Group):
                    locate_group(child, level + 1)
        locate_group(hf)
        if len(groups) != 1:
            raise ValueError(
                f"Expected one info struct group with fields {FIELDS}; found {len(groups)}. "
                f"Top-level keys: {list(hf.keys())[:20]}"
            )
        struct = groups[0]
        names_ds, idxs_ds = struct[FIELDS[0]], struct[FIELDS[1]]
        if not (isinstance(names_ds, h5py.Dataset) and isinstance(idxs_ds, h5py.Dataset)):
            raise TypeError("Info fields are not HDF5 datasets")
        if names_ds.shape != idxs_ds.shape:
            raise ValueError(f"Field shapes differ: {names_ds.shape} vs {idxs_ds.shape}")
        # Typical MATLAB 7.3 struct: arrays of HDF5 object references, one per segment.
        print(f"Found info structure: {struct.name} | records: {names_ds.size:,}", flush=True)
        print(f"Fields: {FIELDS[0]} [{names_ds.dtype}], {FIELDS[1]} [{idxs_ds.dtype}]", flush=True)
        name_cells = names_ds[()].ravel(order="F")
        idx_cells = idxs_ds[()].ravel(order="F")
        names_ref = h5py.check_dtype(ref=names_ds.dtype) is not None
        idxs_ref = h5py.check_dtype(ref=idxs_ds.dtype) is not None

        def get_scalar(cell, is_ref):
            if not is_ref:
                return cell
            if not cell:
                raise ValueError("Encountered empty HDF5 reference")
            target = hf[cell]
            if not isinstance(target, h5py.Dataset):
                raise TypeError(f"Expected scalar/string HDF5 dataset, got {type(target).__name__}")
            return target[()]

        def to_text(val):
            if isinstance(val, bytes):
                return val.decode("utf-8").strip().strip("\x00")
            if isinstance(val, str):
                return val.strip().strip("\x00")
            a = np.asarray(val)
            if a.dtype.kind in "iu":
                return "".join(chr(int(x)) for x in a.ravel(order="F") if x != 0).strip()
            if a.dtype.kind in "US":
                return "".join(str(x) for x in a.ravel(order="F")).strip()
            if a.dtype.kind == "O" and a.size == 1:
                return to_text(a.item())
            raise TypeError(f"Unsupported Subj_Name dtype: {a.dtype}")

        def to_index(val):
            arr = np.asarray(val)
            if arr.size != 1:
                raise ValueError(f"Expected scalar Subj_SegIDX, got shape {arr.shape}")
            v = float(arr.reshape(-1)[0])
            if not np.isfinite(v) or v < 1 or v != int(v):
                raise ValueError(f"Invalid MATLAB 1-based Subj_SegIDX: {v}")
            return int(v)

        out = []
        for n, (name_cell, idx_cell) in enumerate(zip(name_cells, idx_cells), 1):
            name = to_text(get_scalar(name_cell, names_ref))
            seg_idx = to_index(get_scalar(idx_cell, idxs_ref))
            out.append((name, seg_idx))
            if progress_every and n % progress_every == 0:
                print(f"  Read {n:,}/{len(name_cells):,} records "
                      f"({time.monotonic()-start:.1f}s elapsed)", flush=True)
        return out


def read_standard_info(path: Path):
    varnames = [name for name, _shape, _typ in whosmat(path)]
    if not varnames:
        raise ValueError("No MATLAB variables in file")
    data = loadmat(path, variable_names=varnames[:1], struct_as_record=True, squeeze_me=False)
    main = np.asarray(data[varnames[0]]).ravel(order="F")
    if not main.dtype.names or not set(FIELDS).issubset(main.dtype.names):
        raise ValueError(f"First MAT variable {varnames[0]} has no {FIELDS} fields")

    def name_text(v):
        v = np.asarray(v)
        if v.dtype.kind == 'U':
            return ''.join(v.ravel(order='F')).strip()
        if v.dtype.kind == 'S':
            return ''.join(x.decode('utf-8') for x in v.ravel(order='F')).strip()
        if v.dtype.kind in 'iu':
            return ''.join(chr(int(x)) for x in v.ravel(order='F') if x).strip()
        if v.dtype.kind == 'O' and v.size == 1:
            return name_text(v.item())
        raise ValueError(f"Cannot read Subj_Name dtype {v.dtype}")
    return [(name_text(r['Subj_Name']), int(np.asarray(r['Subj_SegIDX']).item())) for r in main]


def csv_output(path, headers, rows):
    with path.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    argp = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argp.add_argument('info_file', type=Path)
    argp.add_argument('--output-dir', type=Path, default=Path('pulsedb_v2_checklist'))
    argp.add_argument('--segments-dir', type=Path, default=None, help='Optional downloaded subject .mat folder')
    argp.add_argument('--progress-every', type=int, default=5000, help='Display progress every N entries')
    args = argp.parse_args()
    if not args.info_file.is_file():
        argp.error(f'Missing file: {args.info_file}')
    if args.segments_dir is not None and not args.segments_dir.is_dir():
        argp.error(f'Not a subject folder: {args.segments_dir}')

    t0 = time.monotonic()
    print(f'Reading only two fields from {args.info_file} ...', flush=True)
    if h5py.is_hdf5(args.info_file):
        rows = read_hdf5_info(args.info_file, args.progress_every)
        fmt = 'MATLAB v7.3 (HDF5)'
    else:
        rows = read_standard_info(args.info_file)
        fmt = 'Standard MATLAB MAT'
    if not rows:
        raise ValueError('No records were found')

    grouped = defaultdict(list)
    for name, idx in rows:
        if not NAME_RE.fullmatch(name):
            raise ValueError(f'Unexpected VitalDB subject name {name!r} (expected p######_1)')
        grouped[name].append(idx)
    ordered = [(name, idx) for name in sorted(grouped) for idx in grouped[name]]
    duplicate_pairs = sum(count - 1 for count in Counter(ordered).values() if count > 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    chosen = [(i, name, name[:7] + '.mat', idx, idx - 1)
              for i, (name, idx) in enumerate(ordered)]
    csv_output(args.output_dir / 'selected_segments.csv',
               ['subset_row_0based', 'Subj_Name', 'subject_filename',
                'Subj_SegIDX_matlab_1based', 'segment_index_python_0based'], chosen)

    by_file = defaultdict(list)
    for name, idx in ordered:
        by_file[name[:7] + '.mat'].append((name, idx))
    filenames = sorted(by_file)
    files_table = []
    for filename in filenames:
        rr = by_file[filename]
        ix = [i for _, i in rr]
        files_table.append((filename, len({n for n, _ in rr}), len(rr), len(set(ix)),
                            min(ix), max(ix), ';'.join(sorted({n for n, _ in rr}))))
    csv_output(args.output_dir / 'required_subject_files.csv',
               ['filename', 'number_of_subject_names', 'selected_records',
                'unique_segment_indices', 'min_matlab_index', 'max_matlab_index', 'Subj_Names'], files_table)
    (args.output_dir / 'download_filenames.txt').write_text('\n'.join(filenames) + '\n')
    missing = None
    if args.segments_dir is not None:
        missing = [f for f in filenames if not (args.segments_dir / f).is_file()]
        (args.output_dir / 'missing_files.txt').write_text('\n'.join(missing) + ('\n' if missing else ''))

    # File hash is for reproducibility, reading bytes sequentially only; no decompression.
    sha256 = hashlib.sha256()
    with args.info_file.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            sha256.update(block)
    report = {
        'input': str(args.info_file.resolve()), 'sha256': sha256.hexdigest(),
        'format': fmt, 'number_of_selected_segments': len(chosen),
        'number_of_unique_Subj_Name': len(grouped),
        'number_of_unique_source_mat_files': len(filenames),
        'duplicate_subject_segment_pairs': duplicate_pairs,
        'records_per_subject_name': dict(sorted(Counter(n for n, _ in ordered).items())),
        'matlab_indices_are_1_based': True,
        'subset_row_order': 'MATLAB unique(Subj_Name) sorted; Info order within each subject',
        'missing_source_mat_files': len(missing) if missing is not None else None,
        'notes': ['Only Subj_Name and Subj_SegIDX are decoded.',
                  'This is a file-index manifest, not timestamp validation.']
    }
    (args.output_dir / 'info_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'\nFinished in {time.monotonic()-t0:.1f} seconds', flush=True)
    print(f'Selected records: {len(chosen):,} | subjects: {len(grouped):,} | .mat files: {len(filenames):,}', flush=True)
    if missing is not None:
        print(f'Missing source files: {len(missing)}', flush=True)
    if duplicate_pairs:
        print(f'WARNING: {duplicate_pairs} duplicate subject-segment pairs', flush=True)
    print(f'Selection file: {(args.output_dir / "selected_segments.csv").resolve()}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TypeError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
