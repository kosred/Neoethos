#!/usr/bin/env python3
"""Export candles from a neoethos-data release to the CSV the controls read.

`python3 scripts/research/export_release_csv.py <dataset-dir> <out-dir>`, where
<dataset-dir> holds the unpacked `symbol=EURUSD/timeframe=*/data.vortex` tree
(needs `pip install vortex-data numpy`). Bars with a non-positive price are
dropped and counted; nothing is filled in.
"""
import argparse
from pathlib import Path

import numpy as np
import vortex

PRICES = ("open", "high", "low", "close")


def export(dataset: Path, out: Path, symbol: str, timeframe: str) -> None:
    source = dataset / f"symbol={symbol}" / f"timeframe={timeframe}" / "data.vortex"
    table = vortex.open(str(source)).to_arrow().read_all()
    columns = {name: table[name].to_numpy() for name in ("timestamp", *PRICES, "volume")}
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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for timeframe in args.timeframes.split(","):
        export(args.dataset, args.out, args.symbol, timeframe)


if __name__ == "__main__":
    main()
