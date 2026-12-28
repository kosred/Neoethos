"""Optional EURUSD vote provenance for the two original dir10 cells.

Only accepts pre-isolated in-memory arrays. No file discovery, rule search, outcome
scoring or execution. Call export(runs, z, stream, symbol="EURUSD") with the original EURUSD
2015-01..2024-12 runs and 2012..2024 label cache. Keep local. Join outcomes later.
"""

import json
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np


def schedule():
    london = ZoneInfo("Europe/London")
    day = datetime(2012, 1, 2, tzinfo=london)
    while day.year <= 2024:
        if day.weekday() < 5:
            for hour in range(7, 20):
                yield int(day.replace(hour=hour).timestamp()) * 1000
        day += timedelta(days=1)


def valid_calendar(runs, z):
    at = np.asarray(z["at"])
    if at.ndim != 1 or at.dtype.kind != "i" or not len(at) or (at[1:] <= at[:-1]).any():
        raise ValueError("Expected strictly increasing UTC milliseconds")
    if at[0] < 1325376000000 or at[-1] >= 1735689600000:
        raise ValueError("Only isolated 2012..2024 data")
    if not np.array_equal(at, np.fromiter(schedule(), dtype=np.int64)):
        raise ValueError("Missing or off-clock EURUSD decisions")
    dates = at.astype("datetime64[ms]").astype("datetime64[M]")
    months = np.arange("2015-01", "2025-01", dtype="datetime64[M]")
    if len(runs) != len(months) or np.shape(z["y10"]) != at.shape:
        raise ValueError("Expected original 120 monthly buckets and aligned labels")
    for run, month in zip(runs, months):
        ix = np.flatnonzero(dates == month)
        if not len(ix) or not np.array_equal(ix, run["rows"]):
            raise ValueError(f"Missing, reordered or mismatched rows in {month}")
    return dates, months


class Trace:
    def __init__(self):
        self.by_row = defaultdict(list)

    def add(self, m, side, members, weights, on):
        if on.ndim != 2 or not (len(members) == len(weights) == len(on)):
            raise ValueError("Unaligned rules")
        if m < 12:
            return
        for rule, t in zip(*np.nonzero(on)):
            self.by_row[m, int(t)].append(
                (int(side), [int(c) for c in members[rule]], float(weights[rule]))
            )

    def triples(self, m, run, past):
        # The base rate for BOTH lists is the training fraction of up-first labels.
        n_clear = np.count_nonzero(np.abs(past) == 1)
        if not n_clear:
            raise ValueError("No previous resolved labels")
        p = np.count_nonzero(past == 1) / n_clear
        for sign in (1, -1):
            key = f"triples_dir10_{sign}_"
            n = run[key + "n"]
            # In bucket.py the short list applies minus twice (trust, then side).
            weights = (run[key + "hits"] - p * n) / (n + 300)
            on = np.unpackbits(run[key + "on"], axis=1)[:, :len(run["rows"])]
            self.add(m, sign, run[key + "members"], weights, on)

    def records(self, m, at, votes, limit):
        if len(at) != len(votes) or not np.isfinite(votes).all():
            raise ValueError("Invalid votes")
        for t, (utc_ms, vote) in enumerate(zip(at, votes)):
            active = self.by_row.pop((m, t), [])
            net = sum(weight for _, _, weight in active)
            if (not active and vote != 0) or not np.isclose(net, vote, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Vote reconstruction failed at {utc_ms}")
            if not active:
                status = "silent"
            elif vote == 0:
                status = "cancelled"
            elif limit is None:
                status = "no_threshold"
            else:
                status = "high" if abs(vote) > limit else "below_or_equal"
            yield dict(utc_ms=int(utc_ms), vote=float(vote), limit=limit,
                       status=status, active=active)


def export(runs, z, stream, *, symbol, decide_fn=None):
    """Write JSON lines. Each active item is [list side, condition IDs, signed weight].
    Decode each condition ID with divmod(id, 6) into columns.txt index and KINDS.
    Use a fresh temporary stream. Discard it on any exception or incomplete run.
    """
    if symbol != "EURUSD":
        raise ValueError("EURUSD only")
    dates, months = valid_calendar(runs, z)
    if decide_fn is None:
        from evaluate import decide as decide_fn

    for bucket, way in (("triples_dir10", "all"), ("pairs_dir10", "proven")):
        trace = Trace()
        votes = decide_fn(way, bucket, runs, z, observe=trace.add if way == "proven" else None)
        if len(votes) != len(runs):
            raise ValueError("Missing month of votes")
        for m in range(12, len(runs)):
            run = runs[m]
            if way == "all":
                past = (dates >= months[m] - 36) & (dates < months[m])
                trace.triples(m, run, z["y10"][past])
            recent = np.abs(np.concatenate(votes[m - 6:m]))
            recent = recent[recent > 0]
            limit = float(np.quantile(recent, 0.8)) if len(recent) >= 50 else None
            for rec in trace.records(m, z["at"][run["rows"]], votes[m], limit):
                stream.write(json.dumps(dict(bucket=bucket, way=way, **rec), allow_nan=False) + "\n")
        if trace.by_row:
            raise ValueError("Unmatched active rules")
