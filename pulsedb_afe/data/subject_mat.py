"""Port of SubjectMat from PulseDB_v2_raw_to_model_validation.py.

Supports MATLAB v7.3 (HDF5) cell arrays via object references, and v7 via scipy.io.
Contract used by the pipeline (matches PulseDB_v2_model_identity.py):
    SubjectMat(path, max_cache=512)          # context manager
    mat.n                                    # number of segments in Subj_Wins
    mat.fields                               # set of field names
    mat.get(index, field)  -> 1-D float64 array, length 1250 (PPG_*) or 1250 (T)
    mat.close() / with-block
"""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


class SubjectMat:
    def __init__(self, path, max_cache: int = 512):
        self.path = Path(path)
        self.h5 = h5py.is_hdf5(str(path))
        self.cache: OrderedDict = OrderedDict()
        self.max_cache = max_cache
        self.file = None
        if self.h5:
            self.file = h5py.File(path, "r")
            if "Subj_Wins" not in self.file:
                raise ValueError(f"Subj_Wins missing from {path}")
            self.data = self.file["Subj_Wins"]
            if not isinstance(self.data, h5py.Group):
                raise ValueError("HDF5 Subj_Wins is not a group")
            self.fields = set(self.data.keys())
            self.n = int(np.prod(self.data["PPG_Record"].shape))
        else:
            obj = loadmat(path, struct_as_record=False, squeeze_me=False)
            self.data = np.asarray(obj["Subj_Wins"]).ravel(order="F")
            self.n = len(self.data)
            self.fields = set(self.data[0]._fieldnames) if self.n else set()

    def get(self, index: int, field: str) -> np.ndarray:
        key = (index, field)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if field not in self.fields:
            raise KeyError(f"No {field} in {self.path.name}")
        if not (0 <= index < self.n):
            raise IndexError(f"segment index={index} out of bounds (size={self.n})")
        if self.h5:
            ds = self.data[field]
            pos = np.unravel_index(index, ds.shape, order="F")
            el = ds[pos]
            if h5py.check_dtype(ref=ds.dtype) is not None:
                if not el:
                    return np.array([], dtype=np.float64)
                el = self.file[el][()]
        else:
            el = getattr(self.data[index], field)
        ans = np.array(el, dtype=np.float64).ravel(order="F")
        ans.setflags(write=False)   # cached arrays are shared: make accidental in-place edits fail loudly
        self.cache[key] = ans
        if len(self.cache) > self.max_cache:
            self.cache.popitem(last=False)
        return ans

    def close(self):
        if self.file is not None:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()