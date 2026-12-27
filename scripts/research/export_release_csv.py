#!/usr/bin/env python3
"""Export candles from a neoethos-data release to the CSV the controls read.

`python3 scripts/research/export_release_csv.py <dataset-dir> <out-dir>`, where
<dataset-dir> holds the unpacked `symbol=EURUSD/timeframe=*/data.vortex` tree
(needs `pip install vortex-data numpy`). Only bars that end by 2025-01-01 are
written, because the later data is sealed. Bars with a non-positive price are
dropped and counted; nothing is filled in.

Some feeds in the release (EURUSD among them) are stamped in broker server time,
Europe/Athens, while the engine and live cTrader bars use UTC; those stamps are
converted. Until the week that ended on 2014-11-21 the same feeds carry
Europe/Berlin time, one hour less (seen in every US jobs report). The clock is pinned per feed in CLOCKS and not guessed from the rows,
so adding later rows never moves an earlier one. `<out-dir>/manifest.json`
records the clock and a hash of each CSV. The release files hold both periods:
only the reader opens them, and it filters on the timestamp.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

PRICES = ("open", "high", "low", "close")
BROKER_ZONE = ZoneInfo("Europe/Athens")
OLD_BROKER_ZONE = ZoneInfo("Europe/Berlin")
BROKER_ZONE_FROM_MS = 1_416_787_200_000  # stored stamp 2014-11-24 00:00, a Monday
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
UNIT_MS = {"M": 60_000, "H": HOUR_MS, "D": DAY_MS, "W": 7 * DAY_MS, "MN": 31 * DAY_MS}
SEALED_FROM_MS = 1_735_689_600_000  # 2025-01-01; opening it needs the owner's approval
# Stored clock of each feed in release snapshot-2026-08-09.
CLOCKS = {
    **dict.fromkeys("AUDUSD EURGBP EURJPY EURUSD GBPUSD XAUUSD".split(), "broker"),
    **dict.fromkeys("EURAUD EURCAD EURCHF GBPJPY NZDUSD USDCAD USDCHF USDJPY".split(), "utc"),
}


def source_file(dataset: Path, symbol: str, timeframe: str) -> Path:
    return dataset / f"symbol={symbol}" / f"timeframe={timeframe}" / "data.vortex"


def period_ms(timeframe: str) -> int:
    unit = timeframe.rstrip("0123456789")
    return UNIT_MS[unit] * int(timeframe[len(unit):])


def load(source: Path, timeframe: str) -> dict:
    """The bars that end before the sealed period. The reader filters on the
    stored stamps, so no sealed row reaches this script."""
    import vortex  # imported here so the clock rules can be tested without it
    import vortex.expr as ve

    last = ve.literal(vortex.int_(64), SEALED_FROM_MS - period_ms(timeframe))
    table = vortex.open(str(source)).to_arrow(expr=ve.column("timestamp") <= last).read_all()
    return {name: table[name].to_numpy() for name in ("timestamp", *PRICES, "volume")}


def check_clock(hourly_ms: np.ndarray, clock: str) -> None:
    """Check each observed era independently, without reclassifying the feed.

    FX working assumption: the usual Athens Monday 00:00 open maps to
    Berlin Sunday 23:00, or Sunday 21:00/22:00 UTC. Keep the existing
    Monday tolerance for the later broker era. Review exceptions by feed.
    """
    if clock not in ("broker", "utc"):
        raise SystemExit("unknown clock")
    opens = hourly_ms[1:][np.diff(hourly_ms) > 36 * HOUR_MS]
    if not len(opens):
        raise SystemExit("no H1 week openings to validate")
    early = opens < BROKER_ZONE_FROM_MS
    for era, rows in (("early", opens[early]), ("late", opens[~early])):
        if not len(rows):
            continue
        weekday = (rows // DAY_MS + 3) % 7
        hour = rows // HOUR_MS % 24
        if clock == "utc":
            fits = (weekday == 6) & np.isin(hour, (21, 22))
        elif era == "early":
            fits = (weekday == 6) & (hour == 23)
        else:
            fits = weekday == 0
        if np.mean(fits) < 0.9:
            raise SystemExit(f"{era} H1 openings do not fit {clock}: {fits.sum()}/{len(rows)}")


def to_utc(stamps_ms: np.ndarray) -> np.ndarray:
    def convert(stamp: int) -> int:
        wall = datetime.fromtimestamp(stamp // 1000, tz=timezone.utc)
        zone = BROKER_ZONE if stamp >= BROKER_ZONE_FROM_MS else OLD_BROKER_ZONE
        return int(wall.replace(tzinfo=zone).timestamp()) * 1000

    return np.fromiter((convert(int(s)) for s in stamps_ms), np.int64, len(stamps_ms))


def export(dataset: Path, out: Path, symbol: str, timeframe: str, clock: str) -> dict:
    source = source_file(dataset, symbol, timeframe)
    columns = load(source, timeframe)
    if clock == "broker":
        columns["timestamp"] = to_utc(columns["timestamp"])
    keep = np.logical_and.reduce([columns[name] > 0 for name in PRICES])
    target = out / f"{timeframe}.csv"
    with target.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("timestamp_ms,open,high,low,close,volume\n")
        for row in np.flatnonzero(keep):
            prices = ",".join(f"{columns[name][row]:.6f}" for name in PRICES)
            handle.write(f"{int(columns['timestamp'][row])},{prices},{columns['volume'][row]:.2f}\n")
    print(f"{target}: {int(keep.sum())} bars, {int((~keep).sum())} dropped")
    return {
        "csv_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "bars": int(keep.sum()),
        "dropped": int((~keep).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--timeframes", default="H1,H4,D1")
    parser.add_argument("--clock", choices=("utc", "broker"),
                        help="stored clock of a feed that CLOCKS does not list")
    args = parser.parse_args()
    clock = args.clock or CLOCKS.get(args.symbol)
    if clock is None:
        raise SystemExit(f"no pinned clock for {args.symbol}; pass --clock utc or --clock broker")
    check_clock(load(source_file(args.dataset, args.symbol, "H1"), "H1")["timestamp"], clock)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.symbol}: stored stamps are {'broker time, converted to UTC' if clock == 'broker' else 'UTC'}")
    manifest = {
        "symbol": args.symbol,
        "stored_clock": clock,
        "csv_clock": "utc",
        "sealed_from_ms": SEALED_FROM_MS,
        "files": {tf: export(args.dataset, args.out, args.symbol, tf, clock)
                  for tf in args.timeframes.split(",")},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
