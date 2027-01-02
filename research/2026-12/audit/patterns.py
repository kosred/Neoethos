"""The 61 candle patterns of our indicator library against TA-Lib, and whether the right ones would have told us more. python3 patterns.py <data dir of the bucket>"""
import sys
import warnings

import numpy as np
import pandas as pd
import talib as T

from common import WIDTH, Table

warnings.filterwarnings("ignore")


def direction(said, first, week):
    """How often the side that a pattern names came first, and its t by week."""
    q = (said != 0) & (np.abs(first) == 1)
    if q.sum() < 200:
        return np.nan, np.nan
    right = (said[q] == first[q]) - 0.5
    g = pd.Series(right).groupby(week[q]).agg(["sum", "count"])
    return 0.5 + right.mean(), right.mean() / (np.sqrt(((g["sum"] - right.mean() * g["count"]) ** 2).sum()) / q.sum())


def main(data):
    table, rows = Table(data), []
    judged = table.at >= np.datetime64("2016-01").astype("datetime64[ms]").astype(np.int64)
    week = (table.at // 86_400_000 + 3) // 7
    for tf in WIDTH:
        (O, H, L, C, _), _, closed = table.candles(tf)
        warm = closed > 12_000
        for f in T.get_function_groups()["Pattern Recognition"]:
            mine = np.sign(np.nan_to_num(table.ours(f"{tf}|pattern_recognition_{f.lower()}"))) * warm
            theirs = np.where(warm, np.sign(getattr(T, f)(O, H, L, C)[closed]), 0)
            either = (mine != 0) | (theirs != 0)
            rows.append((f, tf, (mine != 0)[warm].mean(), (theirs != 0)[warm].mean(), (mine == theirs)[either].mean() if either.any() else np.nan,
                         *direction(theirs * judged, table.first, week), *direction(mine * judged, table.first, week)))
    r = pd.DataFrame(rows, columns=["pattern", "chart", "ours speaks", "TA-Lib speaks", "agree", "right", "t", "right ours", "t ours"])
    by = r.groupby("pattern")[["ours speaks", "TA-Lib speaks", "agree"]].mean().dropna().sort_values("agree")
    print(f"{len(by)} patterns that ever speak; in {(by['agree'] < 0.5).sum()} ours and TA-Lib agree in less than half of the cases in which one of them speaks, in {(by['agree'] >= 0.95).sum()} in 95% or more")
    print((100 * by[by["agree"] < 0.95]).round(1).to_string())
    for name, t in (("TA-Lib", r["t"].dropna()), ("ours", r["t ours"].dropna())):
        print(f"direction after the pattern, {name}: {len(t)} pattern-charts with 200 cases, |t| above 2 in {(t.abs() > 2).sum()} (luck {0.0455 * len(t):.0f}), largest {t.abs().max():.1f}")
    print(r.dropna(subset=["t"]).sort_values("t", key=np.abs, ascending=False).head(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
