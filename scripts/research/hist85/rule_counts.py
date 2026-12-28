"""PR 62. Integer rule counts only. No prices, fitting, trading or file input.

Columns 0..3: SMA signs at 5,15,30,60. Columns 4..7: late minus early
absolute travel at the same windows. Columns 8..11: London midpoint,
outside range (+ above, - below, 0 inside), prior weekday and 4h signs.
ID = sum(trit[j] * 3**j), ignore=0, positive=1, negative=2.
An observed zero only matches ignore. Keep missing-data diagnostics upstream.
Labels +1,-1,0 mean up, down, neither. Remove unresolved rows upstream.
Run directly for deterministic algebra checks, Python 3.11+ and NumPy.
"""
import numpy as np

POW = 3 ** np.arange(12, dtype=np.int64)
SIZE = 3**12
FLIP = np.array([-1]*4 + [1]*4 + [-1]*4, dtype=np.int8)


def encode(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 12 or not np.isin(x, [-1, 0, 1]).all():
        raise ValueError("expected twelve signed trits per row")
    return (x % 3).astype(np.int64) @ POW


def family():
    ids = np.arange(SIZE)
    depth = np.zeros(SIZE, np.int8)
    mirror = ids.copy()
    for p, flip in zip(POW, FLIP):
        trit = ids // p % 3
        depth += trit != 0
        if flip < 0:
            mirror += ((-trit) % 3 - trit) * p
    return depth, mirror


def fold(a, op):
    # Initially cell zero on an axis means neutral. Overwrite it with
    # the union over all three signs to obtain the wildcard for that fact.
    for p in POW:
        b = a.reshape(-1, 3, p)
        b[:, 0] = op(op(b[:, 0], b[:, 1]), b[:, 2])
    return a


def counts(code, label):
    code, label = np.asarray(code), np.asarray(label)
    if (code.ndim != 1 or code.shape != label.shape or code.dtype.kind != "i"
            or np.any((code < 0) | (code >= SIZE)) or not np.isin(label, [-1, 0, 1]).all()):
        raise ValueError("invalid code or label")
    return tuple(fold(np.bincount(code[label == sign], minlength=SIZE), np.add)
                 for sign in (1, -1, 0))


def pools(raw, mirror):
    """First two arrays are aligned/opposed counts for directional pairs.
    On a self-mirror they remain raw up/down and must not be ranked.
    Report only 0 < id <= mirror[id], retaining raw halves for inspection.
    """
    up, down, neither = raw
    paired = mirror != np.arange(SIZE)
    return (up + paired*down[mirror], down + paired*up[mirror],
            neither + paired*neither[mirror])


def days(code, day, mirror):
    """Distinct days per raw rule and pooled union, including shared days once.
    Pass just move rows for move-days, all resolved rows for coverage-days.
    """
    code, day = np.asarray(code), np.asarray(day)
    if (code.ndim != 1 or code.shape != day.shape or code.dtype.kind != "i"
            or np.any((code < 0) | (code >= SIZE)) or day.dtype.kind != "i"):
        raise ValueError("invalid code or day")
    dates, idx = np.unique(day, return_inverse=True)
    raw, union = np.zeros((2, SIZE), np.int64)
    ones = np.array([i.bit_count() for i in range(256)], np.uint8)
    def pop(x):
        return ones[x.view(np.uint8).reshape(-1, 8)].sum(1, dtype=np.int64)
    for start in range(0, len(dates), 64):
        m = (idx >= start) & (idx < start+64)
        bits = np.zeros(SIZE, np.uint64)
        np.bitwise_or.at(bits, code[m], np.uint64(1) << (idx[m]-start).astype(np.uint64))
        fold(bits, np.bitwise_or)
        raw += pop(bits)
        union += pop(bits | bits[mirror])
    return raw, union


def check():
    depth, mirror = family()
    i = np.arange(SIZE)
    assert np.array_equal(mirror[mirror], i)
    for mask, expected in [((depth > 0) & (depth <= 3), (2048, 992, 64)),
                           (depth > 0, (531440, 265680, 80))]:
        assert (mask.sum(), (mask & (i < mirror)).sum(),
                (mask & (i == mirror)).sum()) == expected
    # Seven hand-specified rows. Direct membership for every ID, including
    # equalities, activity-only rules, both orientations and the empty checksum.
    x = np.array([[0]*12, [1]*12, [-1]*12, FLIP, -FLIP,
                  [1,0,-1]*4, [0,1,-1]*4], dtype=np.int64)
    y = np.array([0,1,-1,1,0,-1,1])
    code = encode(x)
    assert np.array_equal(encode(x*FLIP), mirror[code])
    actual = counts(code, y)
    expected = np.zeros((3, SIZE), np.int64)
    for row, s in zip(x, y):
        hit = np.ones(SIZE, bool)
        for val, p in zip(row, POW):
            digit = i // p % 3
            hit &= (digit == 0) | (digit == val % 3)
        expected[{1:0, -1:1, 0:2}[int(s)]] += hit
    assert np.array_equal(actual, expected)
    aligned, against, neither = pools(actual, mirror)
    assert (aligned[1], against[1], neither[1]) == (2, 2, 1)
    assert (aligned[81], against[81], neither[81]) == (3, 0, 0)
    # First day contains both orientations. Include the 64th and 65th bits.
    code = np.array([1]*65 + [2,2,2], np.int64)
    raw, union = days(code, np.r_[np.arange(65), 0,63,65], mirror)
    assert (raw[1], raw[2], union[1], union[2], union[0]) == (65,3,66,66,66)
    print("All 531440 nonempty masks match direct counts on seven sign rows.")
    print("Main: 992 directional pairs and 64 self-mirrors. Day unions OK.")


if __name__ == "__main__":
    check()
