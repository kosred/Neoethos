"""Stop and target from the indicators' own lines, no ATR and no fixed pips. See PREREG_states.md.

Every indicator that lives at the price (averages, bands, pivots, trailing stops, on all charts) is a line above or below it. For a
buy the stop stands where 75% of the lines below are nearer to the price, the target where 75 or 90% of the lines above are.

python3 lines.py build <data dir>                                       distances at every moment, from now.npy and levels.txt
python3 lines.py judge <usual spread>=<pair>=<data dir>=<m1 npz> ...    the money on minute prices
python3 lines.py test"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topdown"))
from evaluate import by_week, decide
from sure import load, surest

SHARES, LEAST, FEWEST = (0.75, 0.90), 5.0, 20  # shares of the lines, least distance in pips, lines needed on a side
RULES = {"stop 75%, target 90% of the lines": 1, "stop 75%, target 75%": 0}
SHARE = 0.2


def distances(lines):
    """For each moment [above 75%, above 90%, below 75%, below 90%] in pips. `lines` holds price minus line."""
    out = np.full((2 * len(SHARES), lines.shape[1]), np.nan)
    for k, x in enumerate(lines.T):
        x = x[np.isfinite(x)]
        for side, some in enumerate((-x[x < 0], x[x > 0])):
            if len(some) >= FEWEST:
                out[2 * side : 2 * side + 2, k] = np.maximum(np.quantile(some, SHARES), LEAST)
    return out


def build(data):
    data = Path(data)
    now, levels = np.load(data / "now.npy", mmap_mode="r"), [int(x) for x in (data / "levels.txt").read_text().split()]
    far = np.concatenate([distances(np.array(now[:, a : a + 2000])[levels]) for a in range(0, now.shape[1], 2000)], 1)
    np.save(data / "lines.npy", far.astype(np.float32))
    print(f"{len(levels)} lines, distances in pips (above 75%, 90%, below 75%, 90%) in the middle: {np.nanmedian(far, 1).round(1)}, unknown {np.isnan(far).any(0).mean():.3f}")


def judge(*sources):
    from topdown import follow
    pooled = {}
    for spread, pair, data, m1 in (s.split("=") for s in sources):
        z, runs, rows, month, week = load(data, Path(data) / "months")
        scale, m, far = 100 if pair.endswith("JPY") else 1, np.load(m1), np.load(Path(data) / "lines.npy")
        ms, k = np.unique(m["ms"], return_index=True)
        O, H, L, C = (m[n][k] / scale for n in ("open", "high", "low", "close"))
        fee = z["fee"] if "fee" in z else np.full(len(z["at"]), 0.65)
        for bucket in ("triples_dir10", "pairs_dir10"):
            votes = np.concatenate(decide("all", bucket, runs, z))
            chosen = np.flatnonzero(surest(votes, month, SHARE) & z["ok"][rows])
            for name, goal in RULES.items():
                free, out = 0, []
                for q in chosen:
                    r, side = rows[q], 1 if votes[q] > 0 else -1
                    i = np.searchsorted(ms, z["at"][r])
                    if i < free or np.isnan(far[:, r]).any():
                        continue
                    up, down = far[:2, r], far[2:, r]
                    stop, target = (down[0], up[goal]) if side > 0 else (up[0], down[goal])
                    end = pd.Timestamp(z["at"][r], unit="ms", tz="UTC").tz_convert("Europe/London").replace(hour=21).value // 1_000_000
                    pips, free = follow(ms, O, H, L, C, i, end, side, stop * 1e-4, target * 1e-4)
                    out.append((pips, pips - float(spread) - fee[r], stop, target, week[q], month[q]))
                out = np.array(out)
                pooled.setdefault((bucket, name), []).append(out)
                show(pair, bucket, name, out)
    for (bucket, name), parts in pooled.items():
        m, t = show("ALL", bucket, name, np.concatenate(parts))
        if (bucket, name) == ("triples_dir10", list(RULES)[0]):
            print(f"   -> {'PAYS' if m > 0 and t >= 2 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'}")


def show(pair, bucket, name, out):
    gross, net, stop, target, week, month = out.T
    m, t = by_week(net / stop, week.astype(int))
    by_month = pd.Series(net / stop).groupby(month).sum()
    print(f"{pair} {bucket} {name}: {len(out):,} trades, stop {np.median(stop):.0f} and target {np.median(target):.0f} pips in the middle, won {(net > 0).mean():.1%}, average win "
          f"{net[net > 0].mean():+.1f} loss {net[net <= 0].mean():+.1f}, before costs {gross.mean():+.2f} pips, after {net.mean():+.2f}, {m:+.3f} of the risk (t {t:+.1f}), months up {(by_month > 0).mean():.0%}")
    return m, t


def test():
    x = np.r_[-np.arange(1.0, 101), np.arange(1.0, 41)][:, None]  # lines 1 to 100 above, 1 to 40 below
    assert np.allclose(distances(x)[:, 0], [np.quantile(np.arange(1, 101), 0.75), np.quantile(np.arange(1, 101), 0.9), np.quantile(np.arange(1, 41), 0.75), np.quantile(np.arange(1, 41), 0.9)])
    assert (distances(x / 100)[:, 0] == LEAST).all() and np.isnan(distances(x[:110])[2:, 0]).all()
    print("above, below, least distance, too few lines: as they should be")


if __name__ == "__main__":
    {"build": build, "judge": judge, "test": test}[sys.argv[1]](*sys.argv[2:])
