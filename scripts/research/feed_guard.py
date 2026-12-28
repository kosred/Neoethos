"""PR 62: synthetic checks for Nasdaq feed reconciliation. No market data.
Python 3.10+, pandas, NumPy. Run python feed_guard.py.
For 97a5c122 feed.py, call verify_reference(again, rows) in place of line 93.
Use the returned normalized index for any subsequent alignment.
"""
from io import StringIO

import numpy as np
import pandas as pd


def verify_reference(again, rows, expected=2501):
    """Compare corresponding rows only after verifying dates, count and order."""
    ref = rows.copy()
    ref.index = pd.to_datetime(ref.index, format="%Y-%m-%d", errors="raise")
    if not isinstance(again.index, pd.DatetimeIndex):
        raise ValueError("expected replay session dates")
    if (len(ref) != expected or not ref.index.is_unique or ref.index.hasnans
            or not ref.index.is_monotonic_increasing or len(again) != expected
            or not np.array_equal(again.index.to_numpy(), ref.index.to_numpy())):
        raise ValueError("reference dates or order")
    for field in ("gross", "units"):
        a = again[field].to_numpy(dtype=float)
        b = ref[field].to_numpy(dtype=float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("nonfinite " + field)
        if field == "units":
            if not np.array_equal(a, b):
                raise ValueError("unit mismatch")
        elif not np.allclose(a, b, atol=1e-12, rtol=0):
            raise ValueError("gross mismatch")
    return ref


def slope_ok(slope):
    return 0.95 <= slope <= 1.05


def coverage_ok(usable, requested):
    return 0 < requested and 0 <= usable <= requested and 200 * (requested - usable) <= requested


def self_test():
    dates = pd.bdate_range("2016-01-04", periods=30, name="session")
    replay = pd.DataFrame({"gross": np.tile([0., .002, -.001], 10),
                           "units": np.tile([0., 2., 4.], 10)}, index=dates)
    buf = StringIO()
    pd.concat({"control": replay}, axis=1).to_csv(buf)
    buf.seek(0)
    ref = pd.read_csv(buf, header=[0, 1], index_col=0)["control"]
    assert np.array_equal(pd.to_datetime(ref.index), replay.index)
    try:
        replay.units == ref.units
    except ValueError as exc:
        print("Unnormalized comparison:", exc)
    else:
        raise AssertionError("raw label mismatch not reproduced on this pandas build")
    clean = verify_reference(replay, ref, len(dates))
    assert clean.index.equals(replay.index)
    corrupt = [ref.iloc[::-1], ref.iloc[1:]]
    for field, value in [("gross", .0001), ("gross", np.nan), ("units", 2.)]:
        bad = ref.copy()
        bad.iloc[0, bad.columns.get_loc(field)] = value
        corrupt.append(bad)
    for value in (ref.index[1], "2015-12-31"):
        bad = ref.copy()
        bad.index = [value, *ref.index[1:]]
        corrupt.append(bad)
    for bad in corrupt:
        try:
            verify_reference(replay, bad, len(dates))
        except ValueError:
            continue
        raise AssertionError("bad reference accepted")
    # 98% overall agreement but only 80% conditional on either side trading.
    a = np.array([0]*90 + [1]*10)
    b = np.array([0]*90 + [1]*8 + [-1]*2)
    assert (a == b).mean() == .98
    assert (a == b)[(a != 0) | (b != 0)].mean() == .80
    x = replay.gross.to_numpy()
    y = .5*x
    assert np.corrcoef(x, y)[0, 1] > .9999
    assert not slope_ok(np.cov(x, y)[0, 1] / x.var(ddof=1))
    assert slope_ok(.95) and slope_ok(1.05) and not slope_ok(1.05001)
    assert coverage_ok(199, 200) and not coverage_ok(198, 200)
    print("PASS: round trip, 7 corruptions, active sides, scale, inclusive bounds")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for synthetic checks")
    self_test()
