"""Currencies held for weeks, and the positions of leveraged funds. See PREREG_slow.md.

python3 slow.py fetch <cache-dir>    asks ECB, FRED and CFTC until the end of 2024 only
python3 slow.py run <cache-dir>          checks on invented prices; add `real` for the frozen test
"""
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "library"), str(HERE / "from-scratch")]
from fix_quotes import describe
from library import tstat

LAST = "2024-12-31"
# Currency: OECD code of its 3-month rate at FRED, CFTC contract, cost of one side in bp.
COINS = {
    "EUR": ("EZ", "099741", 1.0), "GBP": ("GB", "096742", 1.0), "JPY": ("JP", "097741", 1.0),
    "CHF": ("CH", "092741", 1.5), "CAD": ("CA", "090741", 1.5), "AUD": ("AU", "232741", 1.5), "NZD": ("NZ", "112741", 1.5),
    "SEK": ("SE", None, 3.0), "NOK": ("NO", None, 3.0),
}
HIDDEN = (("2013-10-01", "2013-10-22"), ("2018-12-24", "2019-03-05"), ("2023-01-31", "2023-03-14"))
LAUNCH = "2010-07-22"  # the CFTC began this report then and rebuilt the years before
SINCE = "2012-08"  # two years of real reports later; the frozen first run began in 7/2008
RISK, YEAR, CROWD, PAST, LEAST = 0.10, 252, 0.90, 156, 104
FUNDS = [c for c, (_, code, _) in COINS.items() if code]


def fetch(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    get = lambda name, url: subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "120", "-o", str(cache / name), url], check=True)
    get("ecb.csv", f"https://data-api.ecb.europa.eu/service/data/EXR/D.USD+{'+'.join(c for c in COINS if c != 'EUR')}.EUR.SP00.A?startPeriod=1999-01-01&endPeriod={LAST}&format=csvdata&detail=dataonly")
    for code in ["US"] + [x[0] for x in COINS.values()]:
        get(f"rate_{code}.csv", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=IR3TIB01{code}M156N&cosd=1998-01-01&coed={LAST}")
    codes = ",".join(f"%27{x[1]}%27" for x in COINS.values() if x[1])
    get("cftc.csv", "https://publicreporting.cftc.gov/resource/gpe5-46if.csv?$select=report_date_as_yyyy_mm_dd,cftc_contract_market_code,open_interest_all,lev_money_positions_long,lev_money_positions_short"
        f"&$where=report_date_as_yyyy_mm_dd%20%3C=%20%27{LAST}%27%20AND%20cftc_contract_market_code%20in%20({codes})&$order=report_date_as_yyyy_mm_dd&$limit=50000")


def load(cache):
    cache = Path(cache)
    e = pd.read_csv(cache / "ecb.csv", parse_dates=["TIME_PERIOD"]).pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE").dropna(subset=["USD"]).ffill()
    spot = pd.DataFrame({c: e.USD / (1.0 if c == "EUR" else e[c]) for c in COINS})  # dollars for one unit
    rate = {}
    for coin, code in [("USD", "US")] + [(c, x[0]) for c, x in COINS.items()]:
        r = pd.read_csv(cache / f"rate_{code}.csv", index_col=0, parse_dates=True).iloc[:, 0]
        r.index = r.index + pd.DateOffset(months=2)  # the average of a month is used from the end of the next one
        rate[coin] = r.reindex(spot.index, method="ffill")
    rate = pd.DataFrame(rate)
    f = pd.read_csv(cache / "cftc.csv", parse_dates=["report_date_as_yyyy_mm_dd"], dtype={"cftc_contract_market_code": str})
    f["net"] = (f.lev_money_positions_long - f.lev_money_positions_short) / f.open_interest_all
    funds = f.pivot_table(index="report_date_as_yyyy_mm_dd", columns="cftc_contract_market_code", values="net")
    funds = funds[[COINS[c][1] for c in FUNDS]].set_axis(FUNDS, axis=1)
    assert max(spot.index[-1], funds.index[-1]) < pd.Timestamp("2025-01-01")
    return spot, rate, funds


def crowded(funds, days):
    """Share of the past three years below today's net position, dated one week after the report.
    `weights` waits one more day, so a Tuesday report first trades on Wednesday of the next week.
    Reports that were rebuilt later or published late never count, not even as history."""
    known = funds.copy()
    known[known.index <= LAUNCH] = np.nan
    for a, b in HIDDEN:
        known.loc[a:b] = np.nan
    v = known.to_numpy()
    place = np.full(v.shape, np.nan)
    for i in range(LEAST, len(v)):
        past = v[max(0, i - PAST) : i]
        enough = np.isfinite(v[i]) & (np.isfinite(past).sum(axis=0) >= LEAST)
        place[i] = np.where(enough, (past < v[i]).sum(axis=0) / np.maximum(np.isfinite(past).sum(axis=0), 1), np.nan)
    place = pd.DataFrame(place, known.index + pd.Timedelta(days=7), known.columns)
    return place.reindex(days, method="ffill", tolerance=pd.Timedelta(days=7))


def weights(spot, rate, funds):
    """Weights wanted at the end of each day, from data of the day before."""
    days = spot.index
    gain = np.log(spot).diff() + rate[list(COINS)].sub(rate.USD, axis=0) / 100 / YEAR
    level = gain.cumsum()
    size = RISK / (gain.rolling(60).std() * YEAR**0.5)
    weekly = pd.Series(days.dayofweek == 2, days)
    # The last day of a month is not known to be the last until the next one, so trade on the first.
    monthly = pd.Series(days.month != np.r_[0, days.month[:-1]], days)

    def pick(score):
        rank = score.rank(axis=1)
        return ((rank >= len(COINS) - 2) * 1.0 - (rank <= 3) * 1.0).where(score.notna().all(axis=1), 0.0) / 6

    place = crowded(funds, days)[FUNDS]
    trend = np.sign(level - level.shift(63))[FUNDS] / len(FUNDS)
    stuck = ((trend > 0) & (place >= CROWD)) | ((trend < 0) & (place <= 1 - CROWD))
    fade = ((place <= 1 - CROWD) * 1.0 - (place >= CROWD) * 1.0) / len(FUNDS)
    old = np.log(spot).rolling(252).mean().shift(4 * 252 + 126)
    slow = {"CARRY": pick(rate[list(COINS)]), "VALUE": pick(old - np.log(spot)), "YEAR": pick(level - level.shift(252))}
    slow["ALL"] = sum(slow.values()) / 3
    out = {}
    for name, want, when in [("TREND", trend, weekly), ("VETO", trend.where(~stuck, 0.0), weekly), ("FADE", fade, weekly)] + [(n, w, monthly) for n, w in slow.items()]:
        w = (want * size).reindex(columns=list(COINS)).fillna(0.0)
        out[name] = w.shift(1).where(when).ffill().fillna(0.0)
    return out, gain


def money(w, gain, markup):
    side = pd.Series({c: x[2] for c, x in COINS.items()}) / 1e4
    held = w.shift(1).fillna(0.0)
    return ((held * gain.fillna(0.0)).sum(axis=1) - (w.diff().abs() * side).sum(axis=1).shift(1).fillna(0.0) - held.abs().sum(axis=1) * markup / YEAR) * 1e4


def report(spot, rate, funds):
    w, gain = weights(spot, rate, funds)
    for markup in (0.0, 0.01):
        print(f"-- broker margin on swaps {markup:.0%} a year")
        made = {n: money(x, gain, markup) for n, x in w.items()}
        made["VETO-TREND"] = made.pop("VETO") - made["TREND"]
        for name in ("TREND", "VETO-TREND", "FADE", "CARRY", "VALUE", "YEAR", "ALL"):
            x = made[name][SINCE:] if name in ("TREND", "VETO-TREND", "FADE") else made[name]["2005":]
            t, half = tstat(x.to_numpy()), len(x) // 2
            ok = t >= 2.7 and x[:half].mean() > 0 and x[half:].mean() > 0
            print(f"{name:10s} {describe(x)[1]} | t for overlapping days {t:+.2f} -> {'PASS' if ok else 'FAIL'}")
    used = {n: f"{x[SINCE:].abs().sum(axis=1).mean():.1f}" for n, x in w.items()}
    print("average size of all positions together, times the account:", used)


def main(cache):
    spot, rate, funds = load(cache)
    print(f"{len(spot)} days, {len(funds)} fund reports from {funds.index[0].date()}, empty {int(funds.isna().sum().sum())}")
    w, _ = weights(spot, rate, funds)
    cut, rng = pd.Timestamp("2016-03-01"), np.random.default_rng(1)
    changed = [x.copy() for x in (spot, rate, funds)]
    for x in changed:
        x[x.index >= cut] *= rng.uniform(0.7, 1.4, x[x.index >= cut].shape)
    again, _ = weights(*changed)
    print("weights up to the change are the same:", all(np.array_equal(w[n][:cut], again[n][:cut]) for n in w), "| later ones differ:", all(not np.array_equal(w[n][cut:], again[n][cut:]) for n in w))
    walk = np.random.default_rng(2).normal(0, 0.006, spot.shape)
    drift = np.repeat(np.random.default_rng(3).choice([-1, 1], (len(spot) // 250 + 1, spot.shape[1])), 250, axis=0)[: len(spot)] * 0.0006
    print("== invented prices without any pattern")
    report(pd.DataFrame(np.exp(np.cumsum(walk, 0)), spot.index, spot.columns), rate * 0 + 1, funds)
    print("== the same with planted year-long trends")
    report(pd.DataFrame(np.exp(np.cumsum(walk + drift, 0)), spot.index, spot.columns), rate * 0 + 1, funds)
    if "real" in sys.argv:
        print("== real prices")
        report(spot, rate, funds)


if __name__ == "__main__":
    {"fetch": fetch, "run": main}[sys.argv[1]](sys.argv[2])
