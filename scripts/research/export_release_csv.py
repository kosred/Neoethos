#!/usr/bin/env python3
"""Export candles from a neoethos-data release to the CSV the controls read.

`python3 scripts/research/export_release_csv.py <dataset-dir> <out-dir>`, where
<dataset-dir> holds the unpacked `symbol=EURUSD/timeframe=*/data.vortex` tree
(needs `pip install vortex-data numpy`). Bars with a non-positive price are
dropped and counted; nothing is filled in.

Some symbols in the release (EURUSD among them) are stamped in broker server
time, Europe/Athens, while the engine and live cTrader bars use UTC. Those
stamps are converted, so session windows and daily boundaries fall where they
do live. `--clock utc` keeps the stored stamps.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import vortex

PRICES = ("open", "high", "low", "close")
BROKER_ZONE = ZoneInfo("Europe/Athens")
HOUR_MS = 3_600_000


def load(dataset: Path, symbol: str, timeframe: str) -> dict:
    source = dataset / f"symbol={symbol}" / f"timeframe={timeframe}" / "data.vortex"
    table = vortex.open(str(source)).to_arrow().read_all()
    return {name: table[name].to_numpy() for name in ("timestamp", *PRICES, "volume")}


def broker_stamped(hourly_ms: np.ndarray) -> bool:
    """FX closes for the week at 17:00 New York, which is 21:00 or 22:00 UTC, so
    a UTC series has no hourly bar opening at 23:00 on the last day of a week.
    Broker server time (Europe/Athens) does in most weeks."""
    last_of_week = hourly_ms[:-1][np.diff(hourly_ms) > 36 * HOUR_MS]
    if len(last_of_week) == 0:
        raise SystemExit("no weekend gap found; pass --clock utc or --clock broker")
    return bool(np.median(last_of_week // HOUR_MS % 24) >= 23)


def to_utc(stamps_ms: np.ndarray) -> np.ndarray:
    def convert(stamp: int) -> int:
        wall = datetime.fromtimestamp(stamp // 1000, tz=timezone.utc)
        return int(wall.replace(tzinfo=BROKER_ZONE).timestamp()) * 1000

    return np.fromiter((convert(int(s)) for s in stamps_ms), np.int64, len(stamps_ms))


def export(dataset: Path, out: Path, symbol: str, timeframe: str, convert: bool) -> None:
    columns = load(dataset, symbol, timeframe)
    if convert:
        columns["timestamp"] = to_utc(columns["timestamp"])
    keep = np.logical_and.reduce([columns[name] > 0 for name in PRICES])
    target = out / f"{timeframe}.csv"
    with target.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("timestamp_ms,open,high,low,close,volume\n")
        for row in np.flatnonzero(keep):
            prices = ",".join(f"{columns[name][row]:.6f}" for name in PRICES)
            handle.write(f"{int(columns['timestamp'][row])},{prices},{columns['volume'][row]:.2f}\n")
    print(f"{target}: {int(keep.sum())} bars, {int((~keep).sum())} dropped")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--timeframes", default="H1,H4,D1")
    parser.add_argument("--clock", choices=("auto", "utc", "broker"), default="auto",
                        help="what the stored stamps are (auto: read from the H1 weekends)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    convert = args.clock == "broker" or (
        args.clock == "auto"
        and broker_stamped(load(args.dataset, args.symbol, "H1")["timestamp"])
    )
    print(f"{args.symbol}: stored stamps are {'broker time, converted to UTC' if convert else 'UTC'}")
    for timeframe in args.timeframes.split(","):
        export(args.dataset, args.out, args.symbol, timeframe, convert)


if __name__ == "__main__":
    main()
