"""Intraday direction signals on M15 data: trade generation.

PRE-REGISTERED (written before any signal return was computed; nothing below was tuned).
Timing: signal uses closes of bars that have finished; entry = open of the next M15 bar (+DELAY bars);
exit = open at the exit time (last close if the market is shut). Cost = commission + spread * mult,
spread paid on the BUY side of the trade (data are bid), mult 5 in 16:45-18:00 NY, 2 in 18:00-19:00 NY.
F1  momentum / reversal: sign of past k h return (k=1,3,6,24; 24 = 96 traded bars), every full hour,
    hold 1,3,6 h. No price or fill inside the rollover window 16:45-18:15 NY.
F2a time of day: long / short at every UTC hour, hold 1,2,3 h.
F2b own business hours: short base while only the base centre is open (local 08-16 London/NY/Toronto,
    09-17 Frankfurt/Zurich/Tokyo/Sydney/Auckland), long while only the quote centre is open. Both signs.
F3  Asian range 00-07 UTC, first M15 close outside it 07:00-11:00, exit 16:00 UTC; follow / fade;
    exits: time only, stop = range width, stop + target = range width (stop wins inside one bar).
F4  previous NY day (17:00 close) high/low, first M15 close outside it 18:15-15:00 NY; follow / fade;
    exit after 3 h, 6 h or at 16:30 NY.
F5  London 16:00 fix: sign of 15-16 or 12-16 move, trade from 16:00 for 1 or 3 h; sign of 08-15 move,
    trade 15-16; momentum / reversal; all days and last weekday of month; plus plain month-end drift.
POOL  F1, F2b, F3, F4, F5 also pooled over the 13 FX pairs.
"""
import os, sys, pickle
import numpy as np
import pandas as pd
from common import *

DELAY = int(os.environ.get("DELAY", "0"))
T0 = np.datetime64("2011-12-18T00:00", "ms")
T1 = np.datetime64("2025-01-01T00:00", "ms")
BAR = 900_000
NG = int((T1 - T0).astype("int64") // BAR)
assert NG % 96 == 0
GRID = pd.DatetimeIndex((T0.astype("int64") + BAR * np.arange(NG)).astype("datetime64[ms]")).tz_localize("UTC")
UMIN = ((np.arange(NG) % 96) * 15).astype(np.int16)
DAY0 = np.datetime64("2011-12-01", "D")

def local(tz):
    loc = GRID.tz_convert(tz)
    return (np.asarray(loc.hour) * 60 + np.asarray(loc.minute)).astype(np.int16), np.asarray(loc.dayofweek).astype(np.int8), loc.tz_localize(None)

TZ = {"NY": "America/New_York", "LON": "Europe/London"}
NYMIN, _, nyloc = local(TZ["NY"])
TDATE = ((nyloc + pd.Timedelta(hours=7)).values.astype("datetime64[D]") - DAY0).astype(np.int32)   # NY trading date
ND = int(TDATE.max()) + 1
LMIN, LWD, lonloc = local(TZ["LON"])
LDATE = lonloc.values.astype("datetime64[D]")
ROLL = (NYMIN >= 16 * 60 + 45) & (NYMIN < 18 * 60 + 15)
MULT = np.where((NYMIN >= 1005) & (NYMIN < 1080), 5.0, np.where((NYMIN >= 1080) & (NYMIN < 1140), 2.0, 1.0))

CENTRES = {"EUR": ("Europe/Berlin", 9, 17), "CHF": ("Europe/Zurich", 9, 17), "GBP": ("Europe/London", 8, 16),
           "USD": ("America/New_York", 8, 16), "CAD": ("America/Toronto", 8, 16), "JPY": ("Asia/Tokyo", 9, 17),
           "AUD": ("Australia/Sydney", 9, 17), "NZD": ("Pacific/Auckland", 9, 17)}
OPEN = {}
for c, (tz, a, b) in CENTRES.items():
    m, wd, _ = local(tz)
    OPEN[c] = (wd < 5) & (m >= a * 60) & (m < b * 60)

# round trip = spread + commission, in pips
SPREAD = {"EURUSD": .35, "GBPUSD": .7, "AUDUSD": .6, "NZDUSD": 1.0, "USDCAD": .8, "USDCHF": .8, "USDJPY": .5,
          "EURGBP": .6, "EURCHF": 1.0, "EURCAD": 1.3, "EURAUD": 1.4, "EURJPY": .7, "GBPJPY": 1.4, "XAUUSD": 2.0}
COMM = {s: 0.65 for s in SYMS}; COMM["XAUUSD"] = 0.7
PIP = {s: (0.01 if s.endswith("JPY") else 0.0001) for s in SYMS}; PIP["XAUUSD"] = 0.1
BAD_A = (np.datetime64("2014-12-01", "ms"), np.datetime64("2015-01-05", "ms"))   # corrupted prices (see bad.py)

def utc_ms(sym, d):
    """server-stamped symbols use an EU-DST clock (UTC+2/+3); the others are already UTC (see dst*.py)."""
    if sym not in SERVER_SYMS:
        return d.timestamp.values
    srv = pd.DatetimeIndex(pd.to_datetime(d.timestamp.values, unit="ms"))
    u = srv.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC").tz_localize(None)
    return np.where(u.isna(), -1, u.values.astype("datetime64[ms]").astype("int64"))

def grid_arrays(sym):
    d = load_clean(sym, "M15")
    u = utc_ms(sym, d)
    ok = (u >= T0.astype("int64")) & (u < T1.astype("int64"))
    if sym in SERVER_SYMS:
        ok &= ~((u >= BAD_A[0].astype("int64")) & (u < BAD_A[1].astype("int64")))
    d, u = d[ok], u[ok]
    i = (u - T0.astype("int64")) // BAR
    assert np.all(u % BAR == 0) and np.all(np.diff(i) > 0)
    A = {}
    for k, col in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
        x = np.full(NG, np.nan); x[i] = d[col].values; A[k] = x
    return A

def derived(A):
    ex = ~np.isnan(A["O"])
    last = np.maximum.accumulate(np.where(ex, np.arange(NG), -1))
    A["EX"] = ex
    A["LAST"] = last
    A["CFF"] = np.where(last >= 0, A["C"][np.maximum(last, 0)], np.nan)
    A["IDX"] = np.flatnonzero(ex)
    A["POS"] = np.cumsum(ex) - ex          # number of existing bars before slot i
    return A

def generate(sym, A, emit):
    """calls emit(family, name, i_entry, i_exit, direction, exit_price or None)"""
    O, H, L, C, CFF, EX, LAST, IDX, POS = (A[k] for k in ("O", "H", "L", "C", "CFF", "EX", "LAST", "IDX", "POS"))
    clip = lambda i: np.minimum(i, NG - 1)

    def send(fam, name, ie, ix, d, px=None):
        ie = ie + DELAY
        ok = (ie < NG)
        ok[ok] = EX[ie[ok]]
        ok &= (d != 0) & (ix > ie)
        emit(fam, name, ie[ok], clip(ix[ok]), d[ok], None if px is None else px[ok])

    # ---------------- F1 momentum / reversal
    top = np.flatnonzero((UMIN % 60 == 0) & EX)
    top = top[top > 200]
    cl_ex = C[IDX]
    for k in (1, 3, 6, 24):
        sig = C[top - 1]
        if k < 24:
            j = top - 1 - 4 * k
            ref = CFF[j]; refi = np.maximum(LAST[j], 0); ok = (j - LAST[j]) <= 4
        else:
            p = POS[top] - 1 - 96
            refi = IDX[np.maximum(p, 0)]; ref = cl_ex[np.maximum(p, 0)]; ok = (p >= 0) & (top - refi <= 96 * 5)
        ok &= EX[top - 1] & ~np.isnan(ref) & ~ROLL[top] & ~ROLL[top - 1] & ~ROLL[refi]
        r = np.where(ok, np.sign(np.nan_to_num(sig - ref)), 0.0)
        for h in (1, 3, 6):
            ix = top + 4 * h
            r2 = np.where(ROLL[clip(ix)], 0.0, r)
            send("F1", f"mom k={k} h={h}", top, ix, r2)
            send("F1", f"rev k={k} h={h}", top, ix, -r2)
    # ---------------- F2a time of day
    for hr in range(24):
        ie = np.flatnonzero((UMIN == hr * 60) & EX)
        for h in (1, 2, 3):
            for s, lab in ((1.0, "long"), (-1.0, "short")):
                send("F2a", f"{lab} {hr:02d}h UTC hold {h}h", ie, ie + 4 * h, np.full(len(ie), s))
    # ---------------- F2b own business hours
    base, quote = sym[:3], sym[3:]
    if base in OPEN and quote in OPEN:
        def segments(m):
            st = np.flatnonzero(m & ~np.r_[False, m[:-1]]); en = np.flatnonzero(m & ~np.r_[m[1:], False]) + 1
            keep = EX[st]
            return st[keep], en[keep]
        legs = {}
        for leg, mask, s in (("base-hours", OPEN[base] & ~OPEN[quote], -1.0), ("quote-hours", OPEN[quote] & ~OPEN[base], 1.0)):
            st, en = segments(mask)
            if mask.mean() > 0.05 and len(st) > 500:     # EUR/GBP, EUR/CHF have no exclusive hours
                legs[leg] = (st, en, np.full(len(st), s))
        if len(legs) == 2:
            legs["both-legs"] = tuple(np.concatenate([legs["base-hours"][q], legs["quote-hours"][q]]) for q in range(3))
        for leg, (st, en, d) in legs.items():
            send("F2b", f"{leg} weaken-own", st, en, d)
            send("F2b", f"{leg} strengthen-own", st, en, -d)
    # ---------------- F3 Asian range breakout
    nd = NG // 96
    O2, H2, L2, C2, E2 = (x.reshape(nd, 96) for x in (O, H, L, C, EX))
    asian_ok = E2[:, :28].sum(1) >= 20
    hi = np.where(E2[:, :28], H2[:, :28], -np.inf).max(1); lo = np.where(E2[:, :28], L2[:, :28], np.inf).min(1)
    up = np.nan_to_num(C2[:, 28:44], nan=-np.inf) > hi[:, None]
    dn = np.nan_to_num(C2[:, 28:44], nan=np.inf) < lo[:, None]
    anyb = (up | dn).any(1) & asian_ok
    first = (up | dn).argmax(1)
    days = np.flatnonzero(anyb)
    brk = np.where(up[days, first[days]], 1.0, -1.0)
    je = 28 + first[days] + 1 + DELAY                      # entry bar within the day
    keep = (je < 64) & E2[days, np.minimum(je, 95)]
    days, brk, je = days[keep], brk[keep], je[keep]
    R = hi[days] - lo[days]
    ie = days * 96 + je
    ix_time = days * 96 + 64
    px_in = O[ie]
    cols = np.arange(64)
    Hd, Ld, Od = H2[days, :64], L2[days, :64], O2[days, :64]
    live = (cols[None, :] >= je[:, None])
    for s, lab in ((1.0, "follow"), (-1.0, "fade")):
        d = brk * s
        emit("F3", f"{lab} time-exit", ie, ix_time, d, None)
        for tgt, elab in ((False, "stop"), (True, "stop+target")):
            stop = px_in - d * R; target = px_in + d * R
            hs = live & np.where(d[:, None] > 0, Ld <= stop[:, None], Hd >= stop[:, None])
            ht = live & np.where(d[:, None] > 0, Hd >= target[:, None], Ld <= target[:, None]) if tgt else np.zeros_like(hs)
            fs = np.where(hs.any(1), hs.argmax(1), 999); ft = np.where(ht.any(1), ht.argmax(1), 999)
            px = np.full(len(days), np.nan); ix = ix_time.copy()
            st_hit = (fs <= ft) & (fs < 999); tg_hit = (ft < fs)
            r = np.flatnonzero(st_hit)
            gap = Od[r, fs[r]]
            px[r] = np.where(d[r] > 0, np.minimum(stop[r], gap), np.maximum(stop[r], gap)); ix[r] = days[r] * 96 + fs[r]
            r = np.flatnonzero(tg_hit)
            px[r] = target[r]; ix[r] = days[r] * 96 + ft[r]
            emit("F3", f"{lab} {elab}", ie, ix, d, px)
    # ---------------- F4 previous-day high / low
    sm = (NYMIN.astype(int) + 420) % 1440                  # minutes since 17:00 NY
    base_m = EX & ~ROLL
    g = pd.DataFrame({"d": TDATE[base_m], "h": H[base_m], "l": L[base_m]}).groupby("d").agg(h=("h", "max"), l=("l", "min"), n=("h", "size"))
    every = g.index.values                                 # all trading dates; today's own bar count is not used
    g = g[g.n >= 60]
    pdh = np.full(ND, np.nan); pdl = np.full(ND, np.nan); gap_ok = np.zeros(ND, bool)
    dd = g.index.values
    prev = np.searchsorted(dd, every) - 1                  # last full day strictly before today
    has = prev >= 0
    pdh[every[has]] = g.h.values[prev[has]]; pdl[every[has]] = g.l.values[prev[has]]
    gap_ok[every[has]] = (every[has] - dd[prev[has]]) <= 5
    w = np.flatnonzero(EX & (sm >= 75) & (sm < 1320))
    w = w[gap_ok[TDATE[w]]]
    u = C[w] > pdh[TDATE[w]]; v = C[w] < pdl[TDATE[w]]
    w2 = w[u | v]
    _, fi = np.unique(TDATE[w2], return_index=True)
    sigi = w2[fi]
    d_brk = np.where(C[sigi] > pdh[TDATE[sigi]], 1.0, -1.0)
    eod = np.full(ND, -1)
    m = sm == 1410
    eod[TDATE[m]] = np.flatnonzero(m)
    ie = sigi + 1
    end = eod[TDATE[sigi]]
    keep = (ie < NG) & (end > 0)
    ie, end, d_brk = ie[keep], end[keep], d_brk[keep]
    for lab, s in (("follow", 1.0), ("fade", -1.0)):
        for elab, ix in (("3h", np.minimum(ie + 12, end)), ("6h", np.minimum(ie + 24, end)), ("day-end", end)):
            send("F4", f"{lab} exit {elab}", ie, ix, d_brk * s)
    # ---------------- F5 London fix
    def at(minute):
        sel = np.flatnonzero((LMIN == minute) & (LWD < 5))
        return pd.Series(sel, index=LDATE[sel])
    t = pd.concat({k: at(v) for k, v in (("i08", 480), ("i12", 720), ("i15", 900), ("i16", 960))}, axis=1).dropna().astype(int)
    dates = t.index.values.astype("datetime64[D]")
    me = (dates.astype("datetime64[M]") != np.busday_offset(dates, 1).astype("datetime64[M]"))
    i08, i12, i15, i16 = (t[k].values for k in ("i08", "i12", "i15", "i16"))
    def move(a, b):
        ok = EX[a - 1] & EX[b - 1] & EX[b]
        return np.where(ok, np.sign(np.nan_to_num(C[b - 1] - C[a - 1])), 0.0)
    for days_lab, sel in (("all days", np.ones(len(t), bool)), ("month-end", me)):
        for lab, s in (("mom", 1.0), ("rev", -1.0)):
            for wl, a in (("15-16", i15), ("12-16", i12)):
                r = move(a, i16)
                for h in (1, 3):
                    send("F5", f"{lab} of {wl} move, trade 16h+{h} ({days_lab})", i16[sel], (i16 + 4 * h)[sel], s * r[sel])
            send("F5", f"{lab} of 08-15 move, trade 15-16 ({days_lab})", i15[sel], i16[sel], s * move(i08, i15)[sel])
    for s, lab in ((1.0, "long"), (-1.0, "short")):
        send("F5", f"month-end {lab} 15-16", i15[me], i16[me], np.full(me.sum(), s))
        send("F5", f"month-end {lab} 16-17", i16[me], (i16 + 4)[me], np.full(me.sum(), s))

def price_trades(sym, A, ie, ix, d, px):
    exit_px = np.where(A["EX"][ix], A["O"][ix], A["CFF"][ix - 1])
    if px is not None:
        exit_px = np.where(np.isnan(px), exit_px, px)
    gross = d * (exit_px - A["O"][ie]) / PIP[sym]
    cost = COMM[sym] + SPREAD[sym] * MULT[np.where(d > 0, ie, ix)]
    assert np.isfinite(gross).all(), (sym, int((~np.isfinite(gross)).sum()))
    return gross, cost

def main():
    keys, rows = [], []
    for sym in SYMS:
        A = derived(grid_arrays(sym))
        def emit(fam, name, ie, ix, d, px, sym=sym, A=A):
            gross, cost = price_trades(sym, A, ie, ix, d, px)
            day = TDATE[ie]
            agg = np.stack([np.bincount(day, weights=w, minlength=ND) for w in (gross, cost, np.ones(len(ie)), (gross - cost > 0).astype(float))]).astype(np.float32)
            keys.append((fam, sym, name, float((ROLL[ie] | ROLL[ix]).mean()) if len(ie) else 0.0))
            rows.append(agg)
        generate(sym, A, emit)
        print(sym, "done", len(rows), flush=True)
    # pooled over FX pairs
    groups = {}
    for n, (fam, sym, name, tf) in enumerate(keys):
        if fam != "F2a" and sym != "XAUUSD":
            groups.setdefault((fam, name), []).append(n)
    for (fam, name), ids in groups.items():
        keys.append((fam, "POOL", name, float(np.mean([keys[n][3] for n in ids]))))
        rows.append(np.sum([rows[n] for n in ids], axis=0, dtype=np.float32))
    M = np.stack(rows)                       # variants x (gross, cost, n, wins) x days
    np.save(f"daily_d{DELAY}.npy", M)
    pickle.dump({"keys": keys, "DAY0": DAY0, "ND": ND}, open(f"keys_d{DELAY}.pkl", "wb"))
    print("variants", len(keys), "array", M.shape, round(M.nbytes / 1e6), "MB")

if __name__ == "__main__":
    main()
