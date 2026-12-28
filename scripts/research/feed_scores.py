"""PR 62. Reconcile the frozen Nasdaq feed check against both NQ variants.
Python 3.11+ standard library. Run python -I feed_scores.py BAND_DIR where
BAND_DIR is research/2026-12/band at 2943c6c04b044c851309b46f2f5f6acac96c0e73.
Checks the published 2015-24 summaries only. No raw quotes or new backtest.
"""
from csv import DictReader, reader
from hashlib import sha256
from io import StringIO
from math import fsum
from pathlib import Path
from statistics import correlation, linear_regression, mean, median, quantiles
import sys


def pinned(folder, name, digest):
    data = (folder / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(name)
    return StringIO(data.decode("ascii"))


def reconcile(folder):
    ref = reader(pinned(folder, "daily.csv",
                        "dcf279ab84cadfb0f8a8d75cbcf4bfae8b204194d183046d6b471666a9321fd0"))
    days = list(DictReader(pinned(folder, "feed_daily.csv",
                                  "82a2926077ac3a85a5464320c3fcdb0c48cc073d39761082e51a572389973261")))
    rows = DictReader(pinned(folder, "feed_checks.csv",
                             "21d91fcf2da36bc2b9dd7d35202c365b4ae44eab1d61de238058d2f244b06563"))
    names, fields = next(ref), next(ref)
    next(ref)
    keys = list(zip(names, fields, strict=True))
    def columns(variant):
        return [keys.index((variant, field)) for field in ("gross", "units")]

    primary = columns("DECIDES: band and average, 1 minute")
    opposite = columns("opposite band only, 1 minute")
    differing = 0
    for d, r in zip(days, ref, strict=True):
        pair = [float(d["future"]), float(d["future_units"])]
        if d["session"] != r[0] or pair != [float(r[j]) for j in opposite]:
            raise ValueError(d["session"])
        differing += pair != [float(r[j]) for j in primary]
    print("Opposite rows matched", len(days), "differing from DECIDES on gross or units", differing)

    exits = {d["session"]: d["future_exit_ok"] == d["cfd_exit_ok"] == "True" for d in days}
    asked = missing = stale = known = equal = active = matched = 0
    gaps = []
    different = set()
    for r in rows:
        day = r["session"]
        def both(field):
            return r["future_"+field+"_ok"] == r["cfd_"+field+"_ok"] == "True"
        asked += 1
        if both("move"):
            gaps.append(float(r["move_gap_bp"]))
        if not (both("own") and exits[day]):
            missing += 1
        elif not both("side"):
            stale += 1
        if both("side"):
            a, b = int(r["future_side"]), int(r["cfd_side"])
            known += 1
            equal += a == b
            if a != b:
                different.add(day)
            if a or b:
                active += 1
                matched += a == b
    print("Checks, missing, stale, known, equal, active, matched",
          asked, missing, stale, known, equal, active, matched)

    use = [d for d in days if d["usable"] == "True"]
    x, y = ([float(d[k]) for d in use] for k in ("future", "cfd"))
    delta = {d["session"]: b-a for d, a, b in zip(use, x, y, strict=True)}
    if different.intersection(delta) != {d["session"] for d in use if d["equal_sides"] == "False"}:
        raise ValueError("side mismatch")
    yearly = {year: 25200 * mean(t for day, t in delta.items() if day.startswith(str(year)))
              for year in range(2015, 2025)}
    print("Annualized gross gap in pp, CFD minus future", yearly)
    for mismatch in (False, True):
        group = [t for day, t in delta.items() if (day in different) == mismatch]
        print("Different sides", mismatch, "days", len(group),
              "pooled contribution in pp", 25200*fsum(group)/len(use))
    pooled = 25200*mean(delta.values())
    values = (median(gaps), quantiles(gaps, n=100, method="inclusive")[-1],
              equal/known, matched/active, correlation(x, y), linear_regression(x, y).slope,
              abs(pooled), max(map(abs, yearly.values())), missing/asked, stale/asked)
    limits = [(0, 2), (0, 10), (.97, 1), (.95, 1), (.98, 1), (.95, 1.05),
              (0, 1), (0, 1), (0, .005), (0, .05)]
    print("Scores in PREREG_feed order", values)
    print("Missed", [i for i, (v, (lo, hi)) in enumerate(zip(values, limits, strict=True), 1)
                     if not lo <= v <= hi])


if __name__ == "__main__":
    reconcile(Path(sys.argv[1]))
