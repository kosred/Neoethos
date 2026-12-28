"""Independent structural check of PR 62 feed exports at 3a73c912.
Run python feed_schedule.py BAND_DIR [EXPORT_DIR] with Python 3.11+.
Reads pinned calendars and optional summary CSVs only. No raw prices.
Checks row identities, turnover from directions, masks and coverage.
Cannot establish price quality or identify every possible changed signal.
"""
import csv
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def calendar(root):
    def pinned(name, digest):
        data = (root / name).read_bytes()
        require(sha256(data).hexdigest() == digest, name)
        return csv.DictReader(StringIO(data.decode()))

    rows = pinned("sessions.csv", "809b367731c31d857bdcafcd268a3d80f8bb24ffbf69abb888f09b749d01a8ef")
    skip = {r["session"] for r in pinned("left_out.csv", "d0f688bd88a6138003a6648e5a4397f62152ebbfe7cffc2109117e5b0d57a3e9")}
    listed = [r for r in rows if r["session"] != "2020-07-21"][14:]
    result = {}
    for r in listed:
        day = r["session"]
        close = {"13:00": 780, "16:00": 960}[r["closes"]]
        result[day] = () if day in skip else tuple(range(600, close, 30))
    counts = [len(t) for t in result.values()]
    require(len(counts) == 2501 and counts.count(0) == 41 and counts.count(6) == 20
            and counts.count(12) == 2440, "schedule")
    print("listed", len(counts), "eligible", len(counts)-41, "checks", sum(counts),
          "max missing", sum(counts)//200, "max stale", sum(counts)//20)
    return result


def audit(schedule, daily, checks):
    def flag(row, key):
        return {"False": False, "True": True}[row[key]]

    def both(row, part):
        return all([flag(row, p+"_"+part+"_ok") for p in ("future", "cfd")])

    def turnover(s):
        return sum(abs(x-y) for x, y in zip([0]+s, s+[0], strict=True))

    checks = iter(checks)
    asked = missing = stale = known = equal = active = matched = 0
    years = set()
    for (day, times), row in zip(schedule.items(), daily, strict=True):
        require(row["session"] == day, ("daily", day))
        exits = both(row, "exit")
        usable = bool(times) and exits
        a, b = [], []
        for minute in times:
            r = next(checks)
            require((r["session"], int(r["minute"])) == (day, minute), (day, minute))
            u, v = int(r["future_side"]), int(r["cfd_side"])
            require(u in (-1, 0, 1) and v in (-1, 0, 1), "side")
            a.append(u)
            b.append(v)
            move = both(r, "move")
            gap = r["move_gap_bp"]
            require((isfinite(float(gap)) and float(gap) >= 0) if move else gap == "", "move")
            sides, fill = both(r, "side"), both(r, "fill")
            own = both(r, "own") and exits
            usable &= sides and fill
            asked += 1
            missing += not own
            stale += own and not sides
            if sides:
                known += 1
                equal += u == v
                if u or v:
                    active += 1
                    matched += u == v
        require(usable == flag(row, "usable"), ("usable", day))
        require((usable and a == b) == flag(row, "equal_sides"), ("equal", day))
        for feed, seq in (("future", a), ("cfd", b)):
            require(turnover(seq) == float(row[feed+"_units"]), ("units", day, feed))
        if usable:
            years.add(day[:4])
    require(next(checks, None) is None, "extra checks")
    return dict(asked=asked, missing=missing, stale=stale, known=known, equal=equal,
                active=active, matched=matched, absent=sorted({d[:4] for d in schedule}-years))


def self_test():
    day = "2016-01-04"
    times = (600, 630, 660, 690)
    daily = dict(session=day, future_units="4", cfd_units="2", usable="True",
                 equal_sides="False", future_exit_ok="True", cfd_exit_ok="True")
    flags = {p+"_"+q+"_ok": "True" for p in ("future", "cfd")
             for q in ("own", "move", "side", "fill")}
    rows = [dict(session=day, minute=t, future_side=u, cfd_side=v, move_gap_bp="0", **flags)
            for t, u, v in zip(times, [0, -1, 1, 1], [0, 0, 1, 1], strict=True)]

    def check(r, d=daily):
        return audit({day: times}, [d], r)

    require(check(rows) == dict(asked=4, missing=0, stale=0, known=4, equal=3,
                                active=3, matched=2, absent=[]), "baseline")
    late = check(rows, dict(daily, cfd_exit_ok="False", usable="False"))
    require(late["missing"] == 4 and late["known"] == 4 and late["absent"] == ["2016"], "exit")
    for damaged in (rows[::-1], rows[:-1], rows + rows[:1],
                    [dict(r, future_side=1, cfd_side=1) for r in rows],
                    rows[:2] + [dict(rows[2], cfd_side=-1)] + rows[3:]):
        try:
            check(damaged)
        except (ValueError, StopIteration):
            continue
        raise AssertionError("damage missed")
    print("Synthetic checks passed")


if __name__ == "__main__":
    self_test()
    schedule = calendar(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        folder = Path(sys.argv[2])
        with (folder/"feed_daily.csv").open() as f, (folder/"feed_checks.csv").open() as g:
            days = csv.DictReader(f)
            require(days.fieldnames[0] in ("", "session"), "date column")
            days.fieldnames[0] = "session"
            print(audit(schedule, days, csv.DictReader(g)))
