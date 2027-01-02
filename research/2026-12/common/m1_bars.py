"""M1 bid bars 2012-2024 from the data release, written as the records the C tests read.
The broker clock is Europe/Athens (EU daylight saving), checked against UTC-stamped files and US
releases, so London is always server time minus 2 h. Before 24/11/2014 it was Berlin; see `athens`. 2025+ is sealed and never read."""
import collections, os
import numpy as np, vortex

DATA = os.environ.get("NEO_DATA", "/home/claude/data")
RECORD = np.dtype([("day", "<i4"), ("year", "<i4"), ("lm", "<i4"), ("pad", "<i4"),
                   ("o", "<f8"), ("h", "<f8"), ("l", "<f8"), ("c", "<f8")])

def athens(ms):
    """Files that start before 24/11/2014 carry Berlin time until then: always one hour behind Athens."""
    return ms + 3_600_000 * (ms < 1416787200000)

def root(sym):
    return f"{DATA}/x" if sym == "EURUSD" else f"{DATA}/syms/{sym}/x"

def load(sym):
    """Server-time milliseconds and OHLC of the M1 bars, without the broken late-2014 FX weeks."""
    t = vortex.open(f"{root(sym)}/symbol={sym}/timeframe=M1/data.vortex").to_arrow().read_all()
    ms = t["timestamp"].to_numpy().astype(np.int64)
    px = np.stack([t[k].to_numpy() for k in ("open", "high", "low", "close")], 1)
    keep = (px > 0).all(1) & (ms < 1735689600000) & (ms >= 1325376000000)
    if sym != "XAUUSD":
        date = (ms // 86400000).astype("datetime64[D]")
        broken = (date == np.datetime64("2014-11-25")) | (date == np.datetime64("2014-11-26")) | (
            (date >= np.datetime64("2014-12-01")) & (date <= np.datetime64("2014-12-31")))
        keep &= ~broken
    return athens(ms[keep]), px[keep]

def write(sym, ms, px, pad=0):
    """sym.bin: (day, year, London minute, pad, o, h, l, c) per bar, plus a sanity line."""
    days = ms // 86400000
    year = (np.datetime64("1970-01-01") + days).astype("datetime64[Y]").astype(int) + 1970
    out = np.zeros(len(ms), dtype=RECORD)
    out["day"], out["year"], out["lm"] = days, year, ((ms % 86400000) // 60000) - 120
    out["pad"] = pad
    out["o"], out["h"], out["l"], out["c"] = px[:, 0], px[:, 1], px[:, 2], px[:, 3]
    out.tofile(f"{sym}.bin")
    gaps = np.nonzero(np.diff(ms) > 24 * 3600 * 1000)[0]
    first = collections.Counter(((ms[g + 1] % 86400000) // 3600000) for g in gaps)
    rng = np.sort((px[:, 1] - px[:, 2]))
    print(sym, "M1 bars", len(ms), "years", year.min(), year.max(), "hour of first bar after weekend", first.most_common(3),
          "99.99% M1 range", round(float(rng[int(len(rng) * 0.9999)]), 5))
