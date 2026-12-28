"""PR #62. Check necessary consequences of the two reported CFD gaps.
Python 3.11+, beside feed_schedule.py. Supply pinned calendar folder, then
optionally the folder containing only the 2015-24 comparison exports.
Synthetic test uses invented sides and the reported timing as assumptions.
No raw prices. This cannot authenticate the original quotes or the stop.
"""
from csv import DictReader
from math import isfinite
from pathlib import Path
import sys

from feed_schedule import audit, calendar, require

EARLY, LATE = "2015-12-31", "2020-03-23"


def affected(schedule):
    dates = list(schedule)
    i = dates.index(EARLY)
    following = dates[i+1:i+15]
    require(following[0] == "2016-01-04" and following[-1] == "2016-01-22", "dates")
    missing = {EARLY, following[0], LATE}
    # A 13:59 final candle is timely at 14:00, with no possible 14:01 fill.
    # The next three checks lack both move and fill. Each spoils 14 histories.
    invalid = {(d, m) for d in [EARLY] + following for m in schedule[d] if m > 840}
    invalid.update((following[0], m) for m in schedule[following[0]])
    require(len(invalid) == 54, "invalid sides")
    return missing, invalid


def verify(schedule, days, checks):
    stats = audit(schedule, days, checks)
    missing, invalid = affected(schedule)
    for row in days:
        d = row["session"]
        require(isfinite(float(row["future"])), (d, "future"))
        if d == EARLY:
            require(row["cfd"] == "", (d, "no invented close"))
        else:
            require(isfinite(float(row["cfd"])), (d, "CFD"))
        if d in (EARLY, LATE):
            require(row["cfd_exit_ok"] == "False", (d, "exit"))
        if d in missing or any((d, t) in invalid for t in schedule[d]):
            require(row["usable"] == "False", (d, "unusable"))
    for row in checks:
        d, t = row["session"], int(row["minute"])
        if (d, t) in invalid:
            require(row["cfd_side_ok"] == "False", (d, t, "side"))
        if d == EARLY and t >= 840:
            require(row["cfd_fill_ok"] == "False", (d, t, "fill"))
            if t > 840:
                require(row["cfd_move_ok"] == "False", (d, t, "move"))
        if d == "2016-01-04":
            require(row["cfd_own_ok"] == "False", (d, t, "previous close"))
    require(stats["missing"] >= 36 and stats["missing"]+stats["stale"] >= 75, "coverage")
    return stats


def invented(schedule):
    # All other timestamps present, always long on eligible sessions.
    days, checks = [], []
    history = {m: [] for m in range(600, 960, 30)}
    prior_close = True
    for d, times in schedule.items():
        available = set(range(570, 1020))
        if d == EARLY:
            available = set(range(570, 840))
        if d == LATE:
            available -= {959, 960, 961}
        close = 780 if len(times) == 6 else 960
        exit_ok = bool({close, close+1} & available)
        usable = exit_ok and bool(times)
        for t in times:
            move = bool({t-2, t-1} & available)
            fill = bool({t+1, t+2} & available)
            side = prior_close and move and all(history[t][-14:])
            history[t].append(move)
            flags = dict(own=prior_close and move and fill, side=side, move=move, fill=fill)
            usable &= side and fill
            checks.append(dict(session=d, minute=t, future_side=1, cfd_side=1,
                               move_gap_bp="0" if move else "",
                               **{"future_"+p+"_ok": "True" for p in flags},
                               **{"cfd_"+p+"_ok": str(v) for p, v in flags.items()}))
        prior_close = bool({close-1, close-2} & available)
        units = 2 if times else 0
        days.append(dict(session=d, future="0", cfd="" if d == EARLY else "0",
                         future_units=units, cfd_units=units, usable=str(usable),
                         equal_sides=str(usable), future_exit_ok="True", cfd_exit_ok=str(exit_ok)))
    stats = verify(schedule, days, checks)
    require((stats["missing"], stats["stale"], stats["known"]) == (36, 39, 29346), stats)
    require(sum(r["usable"] == "True" for r in days) == 2444, "usable")
    print("Synthetic", stats)
    for day, value in ((EARLY, "0"), (LATE, "")):
        changed = [dict(r, cfd=value) if r["session"] == day else r for r in days]
        try:
            verify(schedule, changed, checks)
        except ValueError:
            continue
        raise AssertionError(day)
    return days, checks


if __name__ == "__main__":
    schedule = calendar(Path(sys.argv[1]))
    invented(schedule)
    if len(sys.argv) == 3:
        root = Path(sys.argv[2])
        with (root/"feed_daily.csv").open() as f, (root/"feed_checks.csv").open() as g:
            days = DictReader(f)
            require(days.fieldnames[0] in ("", "session"), "date")
            days.fieldnames[0] = "session"
            print("Export", verify(schedule, list(days), list(DictReader(g))))
