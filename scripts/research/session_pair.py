"""Fixed EURUSD session diagnostic. No trading, search or gate changes.

Use only separate pre-verified H1/H4/D1 exports with the 18437cf7 pins.
No args runs synthetic checks. One directory runs the exploratory pair.
The H1 00:00-08:00 UTC move predicts continuation vs reversal Tue-Thu.
Entry on 08:00 open or on that bar's close, exit after eight hours.
Both clocks are reported. No picking a winner. Fixed per-lot pip units,
no protective barriers, no exposure sizing or compounding. The drawdown
is measured at exits only. Flat comparator earns zero. Session hours
are UTC year-round. No claim of independent data or executable fills.
"""
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path

H = 3600000
START = 1546300800000
LIMIT = 1735682400000
PINS = {
    "H1": "6b41524bc0d19e9b8d5bd16cb145f1685826046202f49f5c1b12be6e3afbba8a",
    "H4": "1cb02500222a606011270574daca112438fccb64bc619ad95d61c7521346aeff",
    "D1": "311b8761d856fb09b8908a52b4b7687e72c339a37e57f1ade14159a88aa09a0d",
}
COST = D(1) + D(6) / D("9.2")  # 0.8 full spread + 2 x 0.1 slip + fees


def parse(raw, duration):
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    if next(rows) != "timestamp_ms,open,high,low,close,volume".split(","):
        raise ValueError("unexpected columns")
    last = -1
    data = {}
    for stamp, op, hi, lo, cl, volume in rows:
        t = int(stamp)
        if t <= last or t % H or t + duration * H > LIMIT:
            raise ValueError("bar clock or close cutoff")
        last = t
        if t >= START:
            data[t] = D(op), D(cl)
    if not data:
        raise ValueError("no bars in scope")
    return data


def load(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["symbol"], manifest["csv_clock"]) != ("EURUSD", "utc"):
        raise ValueError("expected EURUSD UTC")
    result = {}
    for tf, duration in (("H1", 1), ("H4", 4), ("D1", 24)):
        path = root / (tf + ".csv")
        if path.is_symlink() or not path.is_file():
            raise ValueError(tf)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != PINS[tf] or digest != manifest["files"][tf]["csv_sha256"]:
            raise ValueError("pin mismatch " + tf)
        result[tf] = parse(raw, duration)
    return result["H1"]


def direction(bars, day):
    if any(day+i*H not in bars for i in range(8)):
        return None
    move = bars[day+7*H][1] - bars[day][0]
    return int(move > 0) - int(move < 0)


def outcome(bars, day, sign, delay):
    # Missing prices after a decision must not selectively delete trades.
    if any(day+i*H not in bars for i in range(8, 16+delay)):
        raise ValueError("missing execution bar at UTC day ms " + str(day))
    entry = bars[day+8*H][delay]
    exit_price = bars[day+(15+delay)*H][1]
    gross = sign * (exit_price - entry) * 10000
    carry = (D("-0.6") if sign == 1 else D("0.1")) / 3
    return gross, gross - COST + carry


def report(bars):
    trades = []
    missing = flat = 0
    for day in range(START, LIMIT, 24*H):
        dt = datetime.fromtimestamp(day//1000, timezone.utc)
        if dt.weekday() not in (1, 2, 3):
            continue
        sign = direction(bars, day)
        if sign is None:
            missing += 1
        elif not sign:
            flat += 1
        else:
            trades.append((dt.year, day, sign))
    if not trades:
        raise ValueError("no signals")
    print("trades, incomplete mornings, flat mornings", len(trades), missing, flat)
    print("clock rule gross_pips net_pips max_exit_dd_pips yearly_net_2019_to_2024")
    for delay, clock in enumerate(("open", "close")):
        for mult, rule in ((1, "follow"), (-1, "fade")):
            gross = net = peak = dd = D(0)
            years = [D(0)]*6
            for year, day, sign in trades:
                g, p = outcome(bars, day, mult*sign, delay)
                gross += g
                net += p
                peak = max(peak, net)
                dd = max(dd, peak-net)
                years[year-2019] += p
            print(clock, rule, *(f"{v:.2f}" for v in (gross, net, dd, *years)))


def checks():
    day = START
    bars = {day+i*H: (D("1.1"), D("1.1")) for i in range(17)}
    assert direction(bars, day) == 0
    bars[day+7*H] = D("1.1"), D("1.101")
    assert direction(dict(list(bars.items())[:8]), day) == 1
    bars[day+8*H] = D("1.101"), D("1.102")
    bars[day+15*H] = D("1.102"), D("1.102")
    bars[day+16*H] = D("1.102"), D("1.100")
    assert direction(bars, day) == 1
    for delay, target in enumerate((10, -20)):
        g, p = outcome(bars, day, 1, delay)
        r, q = outcome(bars, day, -1, delay)
        assert g == target and g == -r
        assert abs(p+q + 2*COST + D(1)/6) < D("1e-20")
    del bars[day+9*H]
    try:
        outcome(bars, day, 1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("post-decision gap ignored")
    for hours in (1, 4, 24):
        def row(end):
            return ("timestamp_ms,open,high,low,close,volume\n"
                    f"{end-hours*H},1,1,1,1,10\n").encode()
        assert parse(row(LIMIT), hours)
        try:
            parse(row(LIMIT+H), hours)
        except ValueError:
            continue
        raise AssertionError("late close accepted")


if __name__ == "__main__":
    checks()
    if len(sys.argv) == 1:
        print("synthetic checks passed")
    elif len(sys.argv) == 2:
        report(load(Path(sys.argv[1])))
    else:
        raise SystemExit("expected one separate export directory")
