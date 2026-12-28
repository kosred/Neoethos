"""One table of all indicators at all decision moments, from the exports of positive_control (EXPORT_AT).

python3 features.py <dir with chunks.txt and raw/TF_k> [first month that is searched for] [--here] . Writes now.f32 (columns x moments) and rise.i1 (against the bar
before), columns.txt. A column that lives at the price level (averages, bands, stops) becomes last price minus column,
in pips: above or below it is what a trader reads, not 1.12. Which ones do is decided before the first month that is
searched for, and a column that some export lacks stops the script. Their numbers go to levels.txt. With --here the hour, the
weekday, the move of the last five days and the speed of the market stand at the end as four more columns."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from states import moved, speed


def main(root, first="2015-01", here=False):
    root = Path(root)
    z = np.load(root / "labels.npz")
    at, last = z["at"], z["last"]
    chunks = [line.split() for line in (root / "chunks.txt").read_text().split("\n") if line]
    names = {}
    for tf, k, *_ in chunks:
        names.setdefault(tf, []).append((root / f"raw/{tf}_{k}/names.txt").read_text().split("\n"))
    keep = {tf: lists[0] for tf, lists in names.items()}
    assert all(sorted(other) == sorted(lists[0]) for lists in names.values() for other in lists), "columns differ"
    columns = [f"{tf}|{n}" for tf in keep for n in keep[tf]] + ["here|hour", "here|weekday", "here|five days", "here|speed"] * here
    now = np.lib.format.open_memmap(root / "now.npy", "w+", np.float32, (len(columns), len(at)))
    rise = np.lib.format.open_memmap(root / "rise.npy", "w+", np.int8, (len(columns), len(at)))
    now[:], rise[:] = np.nan, 0
    offset, done = 0, 0
    for tf in keep:
        for lists, (_, k, *_) in zip(names[tf], [c for c in chunks if c[0] == tf]):
            moments = np.loadtxt(root / f"at/{tf}_{k}.txt", dtype=np.int64)
            f = np.fromfile(root / f"raw/{tf}_{k}/features.f32", "<f4").reshape(len(lists), 2, len(moments))
            where, index = np.searchsorted(at, moments), {n: i for i, n in enumerate(lists)}
            assert (at[where] == moments).all()
            for c, n in enumerate(keep[tf]):
                x, before = f[index[n]]
                now[offset + c, where] = x
                rise[offset + c, where] = np.sign(np.nan_to_num(x - before)).astype(np.int8)
            done += len(moments)
        offset += len(keep[tf])
    if here:
        clock = pd.to_datetime(at, unit="ms", utc=True).tz_convert("Europe/London")
        now[offset:] = np.stack([clock.hour, clock.dayofweek, moved(last, z["unit"]), speed(z["unit"])])
    levels, early = [], at < np.datetime64(first).astype("datetime64[ms]").astype(np.int64)
    for c in range(offset):
        x = now[c]
        good = np.isfinite(x) & np.isfinite(last) & early
        if good.sum() > 1000 and np.mean(np.abs(x[good] / last[good] - 1) < 0.05) > 0.9:
            now[c] = (last - x) / 1e-4
            levels.append(c)
    (root / "columns.txt").write_text("\n".join(columns))
    (root / "levels.txt").write_text("\n".join(map(str, levels)))
    print(f"{len(columns)} columns, {len(at)} moments, {len(levels)} at the price level, valid {np.isfinite(now[::50]).mean():.3f}")
    print({tf: (len(keep[tf]), [len(x) for x in names[tf]][:3]) for tf in keep})


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if a != "--here"], here="--here" in sys.argv)
