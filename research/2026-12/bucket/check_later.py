"""Nothing after a month may change it. python3 check_later.py <data dir> <scratch dir> [month]

Builds the table again from exports whose moments after `month` are noise, with noise for the later labels and prices,
and compares features, buckets and votes of the three months up to it to the last bit."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def main(data, scratch, month="2015-03"):
    data, scratch = Path(data).resolve(), Path(scratch).resolve()
    rng = np.random.default_rng(3)
    first = str(np.datetime64(month) - np.timedelta64(2, "M"))
    cut = (np.datetime64(month) + np.timedelta64(1, "M")).astype("datetime64[ms]").astype(np.int64)
    (scratch / "raw").mkdir(parents=True)
    shutil.copy(data / "chunks.txt", scratch)
    shutil.copy(data / "scan.so", scratch)
    (scratch / "at").symlink_to(data / "at")
    for folder in (data / "raw").iterdir():
        moments = np.loadtxt(data / f"at/{folder.name}.txt", dtype=np.int64)
        target = scratch / "raw" / folder.name
        if moments[-1] < cut:
            target.symlink_to(folder)
            continue
        target.mkdir()
        shutil.copy(folder / "names.txt", target)
        f = np.fromfile(folder / "features.f32", "<f4").reshape(-1, 2, len(moments))
        f[:, :, moments >= cut] = rng.normal(size=(f.shape[0], 2, (moments >= cut).sum()))
        f.tofile(target / "features.f32")
    z = dict(np.load(data / "labels.npz"))
    later = z["at"] >= cut
    z["last"][later], z["ok"][later] = 0.5, rng.random(later.sum()) < 0.5
    z["pay"][:, :, later] = rng.normal(size=z["pay"][:, :, later].shape) * 10
    for k in ("y10", "y20"):
        z[k][later] = rng.choice([-1, 0, 1, 2, 3], later.sum())
    np.savez(scratch / "labels.npz", **z)
    subprocess.run([sys.executable, HERE / "features.py", scratch], check=True)
    a, b = np.load(data / "now.npy", mmap_mode="r"), np.load(scratch / "now.npy", mmap_mode="r")
    known = np.searchsorted(z["at"], cut)
    assert np.array_equal(a[:, :known], b[:, :known], equal_nan=True), "a feature changed"
    for root in (data, scratch):
        subprocess.run([sys.executable, HERE / "bucket.py", root, scratch / f"out_{root.name}", first, month], check=True)
    for m in np.arange(np.datetime64(first), np.datetime64(month) + np.timedelta64(1, "M")):
        x, y = [np.load(scratch / f"out_{root.name}/{m}.npz") for root in (data, scratch)]
        different = [k for k in x.files if not np.array_equal(x[k], y[k])]
        assert not different, (m, different)
        print(m, "unchanged:", len(x.files), "tables")


if __name__ == "__main__":
    main(*sys.argv[1:4])
