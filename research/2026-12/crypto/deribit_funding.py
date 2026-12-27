"""Did funding also pay on another exchange, and before 2020-09? (PREREG_carry_final.md)

python3 deribit_funding.py <cache-dir>    asks for 2019-04-01 to 2024-12-29 only.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from fetch import get

URL = "https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name={}&start_timestamp={}&end_timestamp={}"
HOUR = 3_600_000
FIRST, SECOND, SPLIT, END = (np.datetime64(d) for d in ("2019-04-01", "2020-09-07", "2022-11-01", "2024-12-30"))
ms = lambda day: int(day.astype("datetime64[ms]").astype(np.int64))


def hourly(cache, name):
    target = cache / "deribit" / f"{name}.json"
    if not target.exists():
        found = {}
        for start in range(ms(FIRST), ms(END), 25 * 24 * HOUR):
            stop = min(start + 25 * 24 * HOUR, ms(END))
            for row in json.loads(get(URL.format(name, start, stop)))["result"]:
                found[row["timestamp"]] = row["interest_1h"]
            time.sleep(0.1)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(sorted(found.items())))
    # A stamp closes its hour.
    out = np.full((ms(END) - ms(FIRST)) // HOUR, np.nan)
    for stamp, rate in json.loads(target.read_text()):
        h = round((stamp - ms(FIRST)) / HOUR) - 1
        if 0 <= h < len(out):
            out[h] = rate
    return out


def tstat(x):
    e = x - x.mean()
    var = (e @ e + 2 * sum((1 - k / 5) * (e[k:] @ e[:-k]) for k in range(1, 5))) / len(e)
    return x.mean() / np.sqrt(var / len(e))


def main():
    rates = np.stack([hourly(Path(sys.argv[1]), n) for n in ("BTC-PERPETUAL", "ETH-PERPETUAL")])
    print("hours without a rate:", np.isnan(rates).sum(1).tolist(), "of", rates.shape[1])
    weeks = np.nan_to_num(rates).reshape(2, -1, 168).sum(2)
    net = weeks.mean(0) * 2 / 3 - 0.015 / 52
    monday = FIRST + 7 * np.arange(len(net))
    for label, a, b in (("V1", FIRST, SECOND), ("V2", SECOND, END), ("V2 before", SECOND, SPLIT), ("V2 after", SPLIT, END)):
        m = (monday >= a) & (monday < b)
        gross = weeks[:, m].mean(1) * 52
        print(f"{label:9s} {m.sum():3d} weeks: BTC {gross[0]:+.1%} ETH {gross[1]:+.1%} a year, net on capital {net[m].mean() * 52:+.1%}, t {tstat(net[m]):+.2f}")


if __name__ == "__main__":
    main()
