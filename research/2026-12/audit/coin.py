"""The search of ../bucket on a market made of coin tosses: how good do its strategies look on the months they were picked on, and what is left a month later?

python3 coin.py toss <data dir of the bucket> <new dir>, then python3 ../bucket/bucket.py <new dir> <new dir>/months 2018-01 2019-02, then
python3 coin.py report <data dir of the bucket> <new dir>
Candles and indicators stay as they are. Only what came next is tossed again."""
import subprocess
import sys
from pathlib import Path

import numpy as np

PICKED = 100


def toss(data, out):
    data, out = Path(data).resolve(), Path(out)
    (out / "months").mkdir(parents=True)
    z, rng = dict(np.load(data / "labels.npz")), np.random.default_rng(2026)
    for name in ("y10", "y20"):
        z[name] = np.where(np.abs(z[name]) == 1, rng.choice([-1, 1], len(z["ok"])), z[name]).astype(np.int8)
    pay = np.where(rng.random((2, len(z["ok"]))) < 1 / 3, 20.0, -10.0) * z["ok"]
    np.savez(out / "labels.npz", **(z | {"pay": np.broadcast_to(pay, (7, *pay.shape)).astype(np.float32)}))
    for name in ("now.npy", "rise.npy", "columns.txt"):
        (out / name).symlink_to(data / name)
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", out / "scan.so", Path(__file__).parents[1] / "bucket/scan.c", "-lpthread"], check=True)


def report(data, out):
    months = sorted(p.name for p in Path(out, "months").glob("*.npz"))
    print(f"{len(months)} months, {months[0][:7]} to {months[-1][:7]}, the {PICKED} best of each side")
    for name, root in (("real market", Path(data)), ("coin tosses", Path(out))):
        first = np.load(root / "labels.npz")["y10"]
        for depth in ("pairs", "triples"):
            then, later = np.zeros(2), np.zeros(2)
            for month in months:
                r = np.load(root / "months" / month)
                y = first[r["rows"]]
                for side in (1, -1):
                    n, ups = (r[f"{depth}_dir10_{side}_{k}"][:PICKED] for k in ("n", "hits"))
                    then += (ups if side > 0 else n - ups).sum(), n.sum()
                    on = np.unpackbits(r[f"{depth}_dir10_{side}_on"], axis=1)[:PICKED, : len(y)].astype(bool) & (np.abs(y) == 1)
                    later += (on & (y == side)).sum(), on.sum()
            print(f"{name}, {depth}: right {then[0] / then[1]:.1%} in the 36 months they were picked on, {later[0] / later[1]:.1%} in the month after ({later[1]:,.0f} times)")


if __name__ == "__main__":
    {"toss": toss, "report": report}[sys.argv[1]](*sys.argv[2:])
