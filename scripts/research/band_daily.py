"""Audit only the frozen NQ daily export. Python 3.10+, standard library.
Run python band_daily.py PATH_TO_BAND_DIRECTORY from any directory.
Use research/2026-12/band at 6bd2250ac43884702783dd22577254c9a0ff6a58.
No quote loading, signal reconstruction, account sizing or new strategy run.
"""
import csv
import hashlib
import io
import sys
from collections import defaultdict
from datetime import date
from math import fsum, isfinite, prod, sqrt
from pathlib import Path
from statistics import median, stdev

HASHES = {
    'daily.csv': 'dcf279ab84cadfb0f8a8d75cbcf4bfae8b204194d183046d6b471666a9321fd0',
    'left_out.csv': 'd0f688bd88a6138003a6648e5a4397f62152ebbfe7cffc2109117e5b0d57a3e9',
    'sessions.csv': '809b367731c31d857bdcafcd268a3d80f8bb24ffbf69abb888f09b749d01a8ef',
}


def rows(folder, name):
    buf = (folder / name).read_bytes()
    if hashlib.sha256(buf).hexdigest() != HASHES[name]:
        raise ValueError(f'not the frozen export: {name}')
    return list(csv.reader(io.StringIO(buf.decode('ascii'))))


def nw4(x):
    # Zero-padded five-day sums give Bartlett weights 1, .8, .6, .4, .2.
    avg = fsum(x) / len(x)
    e = [0.] * 4 + [v - avg for v in x] + [0.] * 4
    ss = fsum(fsum(e[i:i+5])**2 for i in range(len(x) + 4)) / 5
    return fsum(x) / sqrt(ss)


def annual(x):
    return 252 * fsum(x) / len(x)


def risk(days, x):
    equity = [1.]
    high = 0
    worst = (0., 0, 0)
    longest = 0
    for i, v in enumerate(x, 1):
        equity.append(equity[-1] * (1 + v))
        longest = max(longest, i - high)
        if equity[i] >= equity[high]:
            high = i
        worst = min(worst, (equity[i] / equity[high] - 1, high, i))
    dd, p, q = worst
    recovered = next((i for i in range(q+1, len(equity)) if equity[i] >= equity[p]), None)
    label = ['opening'] + days
    return (equity[-1], dd, label[p], label[q], label[recovered] if recovered else 'open',
            recovered - p if recovered else None, longest, len(x)-high)


def audit(folder):
    cal = dict(rows(folder, 'sessions.csv')[1:])
    excluded = {r[0] for r in rows(folder, 'left_out.csv')[1:]}
    export = rows(folder, 'daily.csv')
    data = export[3:]
    days = [r[0] for r in data]
    assert len(cal) == 2516 and len(excluded) == 41 and len(days) == 2501
    assert days == sorted(set(cal) - {'2020-07-21'})[14:]
    assert excluded <= set(days) and sum(d < '2020' for d in days) == 1244
    for r in data:
        assert len(r) == 19 and r[3] == r[9] == r[15] and r[2] == r[8]
    for j in (1, 7, 13):
        print(export[0][j])
        gross, units, net, points, longs = [], [], [], [], []
        for r in data:
            d = r[0]
            g, u, o, idle, long, n = r[j:j+6]
            g, u, o, long, n = map(float, [g, u, o, long, n])
            assert all(map(isfinite, [g, u, o, long, n]))
            assert o > 0 and (4*o).is_integer()
            assert idle == str(d in excluded) and (d not in excluded or u == 0)
            assert u % 2 == 0 and 0 <= u <= (12 if cal[d] == '13:00' else 24)
            assert u or (g == long == n == 0)
            # P&L in ticks, round trips from turnover, charge each changed unit.
            ticks = round(4*o*g)
            assert abs(4*o*g - ticks) < 1e-8
            assert abs(4*o*long - round(4*o*long)) < 1e-8
            gross.append(ticks / (4*o))
            units.append(int(u))
            net.append(gross[-1] - u/20000)
            points.append((ticks - 3*u)/(4*o))
            longs.append(long)
            assert abs(net[-1]-n) < 1e-14
        rt = sum(units)//2
        print('active, sides, RT, RT/day, annual drag, gross break-even bp',
              sum(u > 0 for u in units), 2*rt, rt, rt/len(days),
              annual(gross)-annual(net), 10000*fsum(gross)/rt)
        for tag, v in [('gross', gross), ('net', net), ('1.5pt', points), ('long', longs),
                       ('short', [a-b for a, b in zip(gross, longs)])]:
            vol = stdev(v)*sqrt(252)
            print(tag, 'annual, vol, Sharpe, NW4', *(round(k, 7) for k in
                  (annual(v), vol, annual(v)/vol, nw4(v))))
            if tag in ('net', '1.5pt'):
                print('wealth, DD, dates, peak-recovery sessions, longest span, pending',
                      risk(days, v))
        h1, h2 = annual(net[:1244]), annual(net[1244:])
        print('half means annualized', h1, h2)
        if j != 1:
            continue
        print('primary PASS', min(h1, h2) > 0 and nw4(net) >= 2.5)
        months, years = defaultdict(list), defaultdict(list)
        for d, v in zip(days, net):
            months[d[:7]].append(v)
            years[d[:4]].append(v)
        m = {k: prod(1+x for x in vs)-1 for k, vs in months.items()}
        worst = min(m, key=m.get)
        print('compounded months, median, worst, negative, zero, inactive', len(m),
              median(m.values()), worst, m[worst], sum(v < 0 for v in m.values()),
              sum(v == 0 for v in m.values()),
              len(set(m) - {d[:7] for d, u in zip(days, units) if u}))
        print('annual sum and compounded return')
        for y, vs in years.items():
            print(y, fsum(vs), prod(1+x for x in vs)-1)
        span = (date.fromisoformat(days[-1])-date.fromisoformat(days[0])).days + 1
        print('calendar CAGR incl first day', prod(1+x for x in net)**(365.2425/span)-1)
        for label, vs in [('post-April-2024', [x for x, d in zip(net, days) if d >= '2024-05']),
                          ('ex-2018', [x for x, d in zip(net, days) if d[:4] != '2018'])]:
            print(label, len(vs), fsum(vs), prod(1+x for x in vs)-1, annual(vs), nw4(vs))
        print('sessions beyond Sep 2024', sum(d >= '2024-10' for d in days))
        # Notional at the signal day's opening reference price. No margin assumption.
        for start, stop, multiplier in [('2015', '2019-05-06', 20), ('2019-05-06', '2025', 2)]:
            active = [(float(r[3]), r[0], u) for r, u in zip(data, units)
                      if u and start <= r[0] < stop]
            price, day, _ = min(active)
            print('multiplier, days, RT, min active open, date, one contract USD',
                  multiplier, len(active), sum(a[2] for a in active)//2, price, day,
                  price*multiplier)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    # Four-day hand checks, including a loss followed by exact recovery.
    assert risk(['a', 'b', 'c', 'd'], [1., -.5, 1., -.25]) == (
        1.5, -.5, 'a', 'b', 'c', 2, 2, 1)
    assert abs(nw4([0., 1., 0., 1.]) - sqrt(20)) < 1e-12
    audit(Path(sys.argv[1]))
