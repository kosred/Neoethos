"""Every indicator of the original VectorTA 0.2.9 against the copy that our program uses, on the same candles.

python3 compare.py <original binary> <our binary> <file with the indicator names> <new dir> <candles.csv> ..."""
import collections
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import talib as T

UNREGISTERED = {"rolling_skewness_kurtosis": "skewness,kurtosis", "rolling_z_score_trend": "zscore,momentum", "historical_volatility_percentile": "hvp,hvp_sma",
                "ict_propulsion_block": ",".join(f"{side}_{what}" for side in ("bullish", "bearish") for what in ("high", "low", "kind", "active", "mitigated", "new"))}


def same(a, b):
    """Share of the candles with the same value, among those where either has one."""
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not (fa | fb).any():
        return 1.0
    size = max(np.std(a[fa]) if fa.any() else 0, np.std(b[fb]) if fb.any() else 0)
    return (fa & fb & (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) <= 1e-6 * size + 1e-12))[fa | fb].mean()


def main(original, ours, names, out, *candles):
    names, out = Path(names).read_text().split(), Path(out)
    jobs = [(who, program, data, name) for name in names for data in candles for who, program in (("original", original), ("ours", ours))]

    def run(job):
        who, program, data, name = job
        place = out / who / Path(data).stem
        place.mkdir(parents=True, exist_ok=True)
        return subprocess.run([program, data, place, f"{name}:{UNREGISTERED.get(name, '')}"], capture_output=True, timeout=300).returncode

    with ThreadPoolExecutor(2) as pool:
        print("runs that broke off:", sum(code != 0 for code in pool.map(run, jobs)))
    found = collections.defaultdict(list)
    for file in sorted((out / "original").rglob("*.f64")):
        other = out / "ours" / file.relative_to(out / "original")
        if other.exists():
            a, b = np.fromfile(file), np.fromfile(other)
            found[file.name.split("~")[0]].append((same(a, b) if len(a) == len(b) else 0.0, file.parent.name, file.stem))
    print(f"{len(names)} indicators, {len(found)} with values from both; {sum(min(v)[0] >= 0.999 for v in found.values())} are the same on over 99.9% of the candles in every output, setting and chart")
    for name, v in sorted(found.items(), key=lambda x: min(x[1])):
        if min(v)[0] < 0.999:
            print(f"   {name}: {min(v)[0]:.1%} of the candles in the worst case ({min(v)[2]}), {sum(x[0] < 0.999 for x in v)} of {len(v)} cases differ")
    for data in candles:
        u = pd.read_csv(data)
        H, L, C = (u[k].to_numpy(float) for k in ("high", "low", "close"))
        for name, judge in (("adxr~-~21", T.ADXR(H, L, C, 21)), ("aroon~up~21", T.AROON(H, L, 21)[1]), ("aroon~down~50", T.AROON(H, L, 50)[0]), ("aroonosc~-~50", T.AROONOSC(H, L, 50))):
            shares = [same(np.fromfile(out / who / Path(data).stem / f"{name}~auto.f64")[1000:], judge[1000:]) for who in ("original", "ours")]
            print(f"   {Path(data).stem} {name} equals TA-Lib: original {shares[0]:.1%}, ours {shares[1]:.1%} of the candles")


if __name__ == "__main__":
    main(*sys.argv[1:])
