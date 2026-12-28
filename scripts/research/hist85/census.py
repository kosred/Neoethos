"""Descriptive EURUSD sign census. PR 62, reviews 6524783364 and 6524829174.
Python 3.11+, NumPy, pandas, system tzdata. Local files only. No trades.
python census.py test
python census.py count /path/to/annual-zips new_folder
python census.py expand days.txt new_folder     # all pairs including by year
"""
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from hashlib import sha256
import base64
import csv
import sys
import zlib

import numpy as np
import hist85 as H
import rule_counts as R

HASH = "790e2d591dae6166873abfe260e691d2c44d0cc34ed4f789219f4cccabc51e80"
W = (5, 15, 30, 60)
LONDON = ZoneInfo("Europe/London")
ROOT = Path(__file__).resolve().parent
DEPTH, MIRROR = R.family()
IDS = np.arange(R.SIZE)
MAIN = np.flatnonzero((DEPTH <= 3) & (IDS < MIRROR))


def calendar():
    d = date(2012, 1, 2)
    while d < date(2020, 1, 1):
        if d.weekday() < 5:
            prev = d - timedelta(days=3 if not d.weekday() else 1)
            def minute(day, h, m):
                return int(datetime(day.year, day.month, day.day, h, m, tzinfo=LONDON).timestamp()) // 60
            yield d.year, minute(d, 0, 0), minute(prev, 19, 59)
        d += timedelta(days=1)


def facts(bars, grid):
    minutes = bars[:, 0]
    def get(times, col):
        i = np.minimum(np.searchsorted(minutes, times), len(minutes)-1)
        return np.where(minutes[i] == times, bars[i, col], 0)
    t = (grid[:, 1, None] + np.arange(435, 1141, 15)).ravel()
    x = np.zeros((len(t), 12), np.int8)
    missing = np.zeros_like(x, bool)
    def put(j, diff, ok):
        x[:, j] = np.where(ok, np.sign(diff), 0)
        missing[:, j] = ~ok
    past = t[:, None] - np.arange(2, 63)
    c = get(past, 4)
    last = c[:, 0]
    travel = np.abs(np.diff(c, axis=1))
    for j, w in enumerate(W):
        h = w // 2
        put(j, w*last - c[:, :w].sum(1), c[:, :w].all(1))
        put(j+4, travel[:, :h].sum(1) - travel[:, w-h:w].sum(1), c[:, :w+1].all(1))
    night = grid[:, 1, None] + np.arange(420)
    highs, lows = get(night, 2), get(night, 3)
    n = np.count_nonzero(highs, axis=1)
    high = highs.max(1).repeat(48)
    low = np.where(lows, lows, 10**9).min(1).repeat(48)
    ok = (last > 0) & (n.repeat(48) >= 378)
    put(8, 2*last-high-low, ok)
    put(9, np.where(last > high, 1, np.where(last < low, -1, 0)), ok)
    for j, old in enumerate((get(grid[:, 2], 4).repeat(48), get(t-242, 4)), 10):
        put(j, last-old, (old > 0) & (last > 0))
    hi, lo = get(past[:, :60], 2), get(past[:, :60], 3)
    width = np.where(lo.all(1), hi.max(1)-lo.min(1), -1)
    return t, x, missing, n, width


def labels(bars, t):
    y = np.full(len(t), 9, np.int8)
    gap, tie = np.zeros((2, len(t)), bool)
    for i, j in enumerate(np.searchsorted(bars[:, 0], t)):
        if j >= len(bars) or bars[j, 0] != t[i]:
            continue
        rows = bars[j:j+60].tolist()
        u, d = [H.settle(rows, int(t[i]), 60, s, rows[0][1]) for s in (1, -1)]
        if u[0] is None or d[0] is None:
            continue
        assert not (u[1] == d[1] == 'win')
        y[i] = int(u[1] == 'win') - int(d[1] == 'win')
        gap[i], tie[i] = u[3] or d[3], u[2] or d[2]
    return y, gap, tie


def scores(a, b):
    n = a+b
    v = np.abs(a-b)
    return np.column_stack((v / (2*np.maximum(n, 1)), v / np.sqrt(np.maximum(n, 1))))


def primary(code, y, shift):
    padded = np.pad(y, (0, 418*240-len(y)), constant_values=9)
    z = np.roll(padded, shift*240)[:len(y)]
    up, dn = [R.fold(np.bincount(code[z == s], minlength=R.SIZE), np.add) for s in (1, -1)]
    a, b = up[MAIN]+dn[MIRROR[MAIN]], dn[MAIN]+up[MIRROR[MAIN]]
    return a, b, scores(a, b)[a+b >= 400].max(axis=0, initial=0)


def controls(x, y, width):
    # Compare late+ with late- within trend sign, weekday, slot, 1-pip band.
    # Each common stratum contributes the smaller of the two group sizes.
    yield "trend_min,activity_min,metric,matched_weight,late_plus,late_minus,delta_pp"
    for j in range(4):
        for k in range(4):
            trend, late = x[:, j], x[:, k+4]
            key = (width//10*240 + np.arange(len(y))%240)*2 + (trend > 0)
            valid = (trend != 0) & (width >= 0) & (y != 9)
            for name, mask, outcome in [('move', valid, y != 0),
                                         ('with_trend', valid & (y != 0), y == trend)]:
                hits, sizes = [], []
                for sign in [1, -1]:
                    take = mask & (late == sign)
                    sizes.append(np.bincount(key[take], minlength=key.max()+1))
                    hits.append(np.bincount(key[take], outcome[take], minlength=key.max()+1))
                weight = np.minimum(*sizes)
                total = weight.sum()
                a, b = [np.dot(weight, h/np.maximum(s, 1))/total if total else np.nan
                        for h, s in zip(hits, sizes)]
                yield f"{W[j]},{W[k]},{name},{total},{a:.7f},{b:.7f},{100*(a-b):.5f}"


def pack(code, y):
    # Unordered counts within each day. No prices or intraday timestamps.
    cells = np.where(y == 9, 0, 1 + 3*code + y%3)
    matrix = np.sort(cells.reshape(-1, 48), axis=1).astype('<u4')
    data = zlib.compress(matrix.T.copy().tobytes(), 9)
    return base64.encodebytes(data).decode('ascii')


def unpack(payload):
    cells = np.frombuffer(zlib.decompress(base64.b64decode(payload)), '<u4').reshape(48, -1).T
    day, _ = np.nonzero(cells)
    a = cells[cells != 0].astype(np.int64)-1
    return a//3, np.array([0,1,-1])[a%3], day


def rollup(code, label, day):
    raw = R.counts(code, label)
    both = R.pools(raw, MIRROR)
    rd, ud = R.days(code, day, MIRROR)
    return np.column_stack((*raw, rd, *both, ud))


def expand(payload, folder):
    code, label, day = unpack(payload)
    years = np.array(list(calendar()))[day, 0]
    for year in [0, *range(2012, 2020)]:
        use = (years == year) if year else np.ones(len(day), bool)
        table = rollup(code[use], label[use], day[use])
        for family, mask in [('main', DEPTH <= 3), ('deep', DEPTH > 3)]:
            i = np.flatnonzero(mask & (IDS > 0) & (IDS <= MIRROR))
            data = np.column_stack((i, MIRROR[i], table[i, :4], table[MIRROR[i], :4], table[i, 4:]))
            np.savetxt(folder/f"{family}-{year or 'all'}.csv", data, delimiter=',', fmt='%d',
                       header='id,mirror,up,down,neither,days,m_up,m_down,m_neither,m_days,with,against,quiet,union_days', comments='')
        if not year:
            np.save(folder/'all.npy', table)

def count(bars, folder):
    digest = sha256(bars.astype('<i8').tobytes()).hexdigest()
    if digest != HASH or bars.shape != (2970850, 5):
        raise ValueError('input differs')
    grid = np.array(list(calendar()))
    t, x, missing, nights, width = facts(bars, grid)
    y, gap, tie = labels(bars, t)
    code = R.encode(x)
    ok = y != 9
    lines = [f"HistData EURUSD M1 Bid 2012-19 {digest}",
             f"starts {len(y)} unresolved {(~ok).sum()} gap {gap.sum()} tie {tie.sum()}",
             f"up {(y==1).sum()} down {(y==-1).sum()} neither {(y==0).sum()}",
             f"nights <378 {(nights<378).sum()} partial accepted {((nights>=378)&(nights<420)).sum()} full {(nights==420).sum()}",
             f"missing facts among resolved {missing[ok].sum(0).tolist()}",
             f"neutral facts among resolved {((x==0)&~missing)[ok].sum(0).tolist()}"]
    payload = pack(code, y)
    (folder/'days.txt').write_text(payload)
    (folder/'controls.csv').write_text('\n'.join(controls(x,y,width))+'\n')
    a, b, obs = primary(code, y, 0)
    null = np.array([primary(code, y, k)[2] for k in range(8,411)])
    np.savetxt(folder/'shifts.csv', np.column_stack((np.arange(8,411), null)),
               fmt=['%d','%.17g','%.17g'], delimiter=',', header='weeks,abs_share_minus_half,z', comments='')
    values = scores(a,b)
    supported = a+b >= 400
    lines.append(f"supported {supported.sum()} of {len(MAIN)} directional pairs")
    rank = np.zeros_like(values, dtype=int)
    for j, name in enumerate(('distance','z')):
        # Small conservative tolerance for numerically identical square-root ratios.
        rank[:,j] = 1 + (null[:, j, None] >= values[None, :, j]-1e-12).sum(0)
        i = np.where(supported, values[:, j], -1).argmax()
        lines.append(f"{name} max {obs[j]:.8f} null97.5 {np.quantile(null[:,j],.975):.8f} "
                     f"p {rank[i,j]}/404 id {MAIN[i]} mirror {MIRROR[MAIN[i]]} with {a[i]} against {b[i]} "
                     f"passing {np.sum(supported & (rank[:,j]<=10))}")
    np.savetxt(folder/'ranks.csv', np.column_stack((MAIN,a,b,supported,rank)), fmt='%d', delimiter=',',
               header='id,with,against,supported,share_numerator,z_numerator',comments='')
    expand(payload,folder)
    table = np.load(folder/'all.npy',allow_pickle=False)
    assert np.array_equal(table[MAIN,4:6], np.column_stack((a,b)))
    assert np.array_equal(table[:,:3].T, R.counts(code[ok], y[ok]))
    assert np.array_equal(table[:,7], R.days(code[ok],np.flatnonzero(ok)//48,MIRROR)[1])
    lines.append('All raw counts and union days reproduced from compressed counts.')
    (folder/'summary.txt').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n')


def test():
    R.check()
    grid = np.array(list(calendar()))
    assert grid.shape == (2087,3) and len(MAIN)==992
    # Monday immediately after the spring clock change.
    g = grid[60:61]
    assert g[0,1] - g[0,2] == 3*1440-1199-60
    m = np.arange(g[0,2],g[0,1]+1201)
    p = 100000+np.arange(len(m))
    bars = np.column_stack((m,p,p+1,p-1,p))
    t,x,miss,n,width = facts(bars,g)
    assert (x==np.array([1]*4+[0]*4+[1]*4)).all() and not miss.any()
    assert n[0]==420 and (width==61).all()
    changed = bars.copy()
    changed[m>=t[0]-1,1:] += 1000
    assert np.array_equal(facts(changed,g)[1][0],x[0])
    for holes in [42,43]:
        v = bars[(m<g[0,1]) | (m>=g[0,1]+holes)]
        assert (facts(v,g)[2][:,8:10]==(holes>42)).all()
    bad = facts(bars[m!=t[0]-6],g)[2][0]
    assert np.all(bad[:8]) and not bad[8:].any()
    assert (labels(bars,t)[0]==0).all()
    bars[m==t[0],2] += 90
    assert labels(bars,t)[0][0]==1
    rev = bars.copy()
    rev[:,1:] = 250000-bars[:,[1,3,2,4]]
    assert np.array_equal(facts(rev,g)[1], x*R.FLIP)
    assert labels(rev,t)[0][0]==-1
    code = R.encode(x)
    y = np.tile([9,1,-1,0],12)
    c,l,d = unpack(pack(code,y))
    assert np.array_equal(R.counts(c,l), R.counts(code[y!=9],y[y!=9]))
    assert len(c)==36 and (d==0).all()
    assert np.array_equal(scores(np.array([250]),np.array([150])),[[.125,5.]])
    testcode = np.ones(418*240,dtype=int)
    ty = np.full_like(testcode,9)
    ty[-480:] = 1
    testcode[6*240:8*240]=2
    a,b,_=primary(testcode,ty,8)
    assert (a[0],b[0])==(0,480)
    print("Calendar, input boundaries, neutral, gaps, mirror, packing, shifts and scores OK")


if __name__ == '__main__':
    if len(sys.argv)==2 and sys.argv[1]=='test':
        test()
    elif len(sys.argv)==4 and sys.argv[1] in ('count','expand'):
        dest=Path(sys.argv[3])
        dest.mkdir()
        if sys.argv[1]=='expand':
            expand(Path(sys.argv[2]).read_text(),dest)
        else:
            with open(ROOT/'manifest.csv') as f:
                manifest={r['file']:r['uncompressed_sha256'] for r in csv.DictReader(f)}
            count(H.load_years(sys.argv[2],manifest,range(2012,2020)),dest)
    else:
        raise SystemExit(__doc__)
