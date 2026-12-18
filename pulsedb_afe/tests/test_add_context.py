import numpy as np
from pulsedb_afe.data.add_context import add_context

FS, N = 125.0, 1250


class FakeMat:
    def __init__(self, starts):
        self.starts = starts; self.n = len(starts)
    def get(self, i, f):
        if f == "T":
            return self.starts[i] + (np.arange(N) + 1) / FS
        return np.full(N, float(i))


def _run(starts, idx, flank=4, **kw):
    m = FakeMat(starts)
    return add_context(m, idx, m.get(idx, "PPG_Record"), m.get(idx, "T"), FS, flank, **kw)


def test_contiguous_join_and_centre_slice():
    st = [10.0 * k for k in range(9)]
    ctx, sl, nl, nr = _run(st, 4)
    assert (nl, nr) == (4, 4) and len(ctx) == 9 * N
    assert np.all(ctx[sl] == 4.0)


def test_flank_limit_and_edges():
    st = [10.0 * k for k in range(9)]
    assert _run(st, 4, flank=2)[2:] == (2, 2)
    assert _run(st, 0)[2:] == (0, 4)
    assert _run(st, 8)[2:] == (4, 0)


def test_gap_stops_chain_both_sides():
    st = [0.0, 10.0, 20.0, 40.0, 50.0, 60.0]      # gap before index 3
    assert _run(st, 2)[2:] == (2, 0)
    assert _run(st, 3)[2:] == (0, 2)


def test_tolerance_factor_is_respected():
    st = [0.0, 10.0 + 0.004, 20.0]               # 4 ms off; 0.05/fs = 0.4 ms
    assert _run(st, 1)[2:] == (0, 0)
    assert _run(st, 1, tol_factor=0.6)[2:] == (1, 0) or _run(st, 1, tol_factor=0.6)[2] == 1
