"""Only the surest 5% of the moments, on forex pairs this search had never seen. See PREREG_pairs.md.

python3 pairs.py judge <out dir> [share=0.05] <pair=data dir> ...   direction on the minute prices, and the list of decisions
python3 pairs.py fill <out dir> <pair> ...             the same decisions at real bid and ask, 2020-04 to 2024-12
python3 pairs.py report <out dir>                      the money"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import by_week, decide
from latency import DAY, entries, weekend
from replay import FIRST, LAST, PATHS, PIP, follow, microseconds, one_at_a_time, quotes
from sure import load, surest

SHARES, DECIDES = (1, 0.2, 0.1, 0.05, 0.02), 0.05
BUCKETS = ("triples_dir10", "pairs_dir10")
RULES = {"1:1": (1, 1), "1:2": (1, 2), "2:2": (2, 2)}  # stop and target in units


def judge(out, *sources):
    ledger, pooled = [], {}
    decides = [float(s[6:]) for s in sources if s.startswith("share=")] or [DECIDES]
    sources = [s for s in sources if not s.startswith("share=")]
    for pair, data in (s.split("=") for s in sources):
        z, runs, rows, month, week = load(data, Path(data) / "months")
        y, year = z["y10"][rows], pd.to_datetime(z["at"][rows], unit="ms").year.to_numpy()
        for bucket in BUCKETS:
            votes = np.concatenate(decide("all", bucket, runs, z))
            side, cells = np.sign(votes), []
            for share in SHARES:
                chosen = surest(votes, month, share) & z["ok"][rows]
                q = chosen & (np.abs(y) == 1)
                right = (side[q] == y[q]) - 0.5
                pooled.setdefault((bucket, share), []).append((right, week[q]))
                m, t = by_week(right, week[q])
                cells.append(f"top {100 * share:.0f}%: {50 + 100 * m:.1f} (n {q.sum():,}, t {t:+.1f})")
                if share == decides[0]:
                    years = {int(k): f"{100 * np.mean(side[q & (year == k)] == y[q & (year == k)]):.0f}% of {(q & (year == k)).sum()}" for k in np.unique(year[q])}
                    ledger += [(pair, bucket, z["at"][r], int(s), z["unit"][r] * 1e4, z["fee"][r]) for r, s in zip(rows[chosen], side[chosen])]
                    for e, name in enumerate(("1:1", "1:2", "2:2")):
                        gross = np.where(side > 0, z["pay"][e, 0, rows], z["pay"][e, 1, rows])
                        risk = z["unit"][rows] * 1e4 * RULES[name][0]
                        m, t = by_week(((gross - z["cost"][rows]) / risk)[chosen], week[chosen])
                        cells.append(f"\n      {name} minute prices, usual costs: {m:+.3f} of the risk (t {t:+.1f})")
            print(f"{pair} {bucket}: " + "  ".join(cells) + f"\n      by year {years}")
    for (bucket, share), parts in pooled.items():
        m, t = by_week(*map(np.concatenate, zip(*parts)))
        verdict = f" -> {'REPEATS' if t >= 2.5 else 'DOES NOT REPEAT'}" if (bucket, share) == (BUCKETS[0], decides[0]) else ""
        print(f"all pairs, {bucket}, top {100 * share:.0f}%: {50 + 100 * m:.1f} (n {sum(len(p[0]) for p in parts):,}, t {t:+.1f}){verdict}")
    pd.DataFrame(ledger, columns=["pair", "bucket", "at", "side", "unit", "fee"]).to_csv(Path(out) / "pairs_ledger.csv", index=False, lineterminator="\n")


def fills(out, *pairs):
    ledger, rows = pd.read_csv(Path(out) / "pairs_ledger.csv"), []
    ledger["month"] = pd.PeriodIndex(pd.to_datetime(ledger["at"], unit="ms"), freq="M")
    for pair in pairs:
        scale = 100 if pair.endswith("JPY") else 1
        for month in pd.period_range(FIRST, LAST, freq="M"):
            part = ledger[(ledger["pair"] == pair) & (ledger["month"] == month)]
            if part.empty:
                continue
            us, bid, ask = quotes(month, f"{pair[:3]}_{pair[3:]}".lower())
            bid, ask = bid / scale, ask / scale
            for row in part.itertuples():
                stamp = pd.Timestamp(row.at, unit="ms")
                decision, end = microseconds(stamp.tz_localize("UTC")), weekend(stamp)
                i = entries(us, decision)[1]
                for name, (stop, goal) in RULES.items():
                    good = i >= 0 and us[i] < end
                    got, other = (follow(us, bid, ask, i, end, way, stop * row.unit, goal * row.unit) if good else (np.nan, 0, 0, 0) for way in (row.side, -row.side))
                    rows.append((pair, row.bucket, row.at, row.side, name, stop * row.unit, row.fee, (ask[i] - bid[i]) / PIP if good else np.nan, got[1], got[0], PATHS[got[3]], got[2], other[0], PATHS[other[3]], other[2]))
            print(pair, month, len(part), flush=True)
    pd.DataFrame(rows, columns=["pair", "bucket", "at", "side", "rule", "stop", "fee", "spread", "entry_us", "pips", "path", "exit_us", "other", "other_path", "other_exit_us"]).round(3).to_csv(Path(out) / "pairs_fills.csv", index=False, lineterminator="\n")


def report(out):
    r = pd.read_csv(Path(out) / "pairs_fills.csv")
    print(f"no entry {(r['path'] == 'no entry').sum() // len(RULES)}, unresolved {(r['path'] == 'unresolved').sum()}")
    r = r[r["path"].isin(("target", "stop", "time"))].sort_values(["pair", "at"])
    r["choice"] = (r["pips"] - r["other"]) / 2 / r["stop"]  # what the chosen side is worth against a fair coin, costs cancel (Ariadne)
    for (bucket, name), g in r.groupby(["bucket", "rule"], sort=False):
        cells = []
        for label, p in [*g.groupby("pair"), ("ALL", g)]:
            m, t = by_week(p["choice"].to_numpy(), ((p["at"] * 1000) // DAY + 3).to_numpy() // 7)
            cells.append(f"{label} {m:+.3f} (t {t:+.1f}, {len(p):,})")
        print(f"{bucket} {name}, chosen against opposite side, in units of the risk: " + "  ".join(cells))
    for bucket in BUCKETS:
        for name in RULES:
            parts = []
            for pair, g in r[(r["bucket"] == bucket) & (r["rule"] == name)].groupby("pair"):
                g = g[one_at_a_time(g["at"].to_numpy() * 1000, g["exit_us"].to_numpy(np.int64))]
                parts.append(g.assign(net=(g["pips"] - g["fee"]) / g["stop"]))
            for label, g in [(p["pair"].iloc[0], p) for p in parts] + [("ALL", pd.concat(parts))]:
                m, t = by_week(g["net"].to_numpy(), ((g["at"] * 1000) // DAY + 3).to_numpy() // 7)
                month = pd.PeriodIndex(pd.to_datetime(g["at"], unit="ms"), freq="M")
                growth = (1 + pd.Series(0.01 * g["net"].to_numpy(), index=month)).groupby(level=0).prod().reindex(pd.period_range(FIRST, LAST, freq="M"), fill_value=1.0) - 1
                verdict = f" -> {'PAYS' if m > 0 and t >= 2 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'}" if (bucket, name, label) == (BUCKETS[0], "2:2", "ALL") else ""
                print(f"{bucket} {name} {label}: {len(g):,} trades, won {(g['net'] > 0).mean():.1%}, stop {g['stop'].median():.0f} pips, spread {g['spread'].mean():.2f}, commission "
                      f"{g['fee'].mean():.2f}, before commission {g['pips'].mean():+.2f} pips, after all {m:+.3f} of the risk (t {t:+.1f}); at 1% risk "
                      f"{growth.mean():+.2%} a month, months up {(growth > 0).sum()}, below 3% {(growth < 0.03).sum()} of {len(growth)}{verdict}")


if __name__ == "__main__":
    {"judge": judge, "fill": fills, "report": report}[sys.argv[1]](*sys.argv[2:])
