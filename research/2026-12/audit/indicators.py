"""Our classic indicators against TA-Lib, and which candle our value belongs to. python3 indicators.py <data dir of the bucket> <m1 npz>"""
import sys
import warnings

import numpy as np
import pandas as pd
import talib as T

from common import PIP, WIDTH, Table, minutes

warnings.filterwarnings("ignore")
PERIODS = {"": 14, "_7": 7, "_21": 21, "_50": 50, "_100": 100, "_200": 200}


def specs(O, H, L, C, V):
    """Our column name and the TA-Lib series it may be; where our default is not written down, a few usual ones."""
    for s, p in PERIODS.items():
        usual = (9, 14, 20, 30) if s == "" else (p,)
        smooth = int(3 * p / 14 + 0.5)  # the library stretches the smoothing with the period
        for name, series in (("adx", T.ADX(H, L, C, p)), ("adxr", T.ADXR(H, L, C, p)), ("dx", T.DX(H, L, C, p)), ("atr", T.ATR(H, L, C, p)), ("cci", T.CCI(H, L, C, p)),
                             ("cmo", T.CMO(C, p)), ("rsi", T.RSI(C, p)), ("willr", T.WILLR(H, L, C, p)), ("mfi", T.MFI(H, L, C, V, p)), ("aroonosc", T.AROONOSC(H, L, p))):
            yield name + s, [series]
        down, up = T.AROON(H, L, p)
        k, d = T.STOCH(H, L, C, p, smooth, 0, smooth, 0)
        for name, series in (("aroon{}_up", up), ("aroon{}_down", down), ("stoch{}_k", k), ("stoch{}_d", d), ("di{}_plus", T.PLUS_DI(H, L, C, p)), ("di{}_minus", T.MINUS_DI(H, L, C, p))):
            yield name.format(s), [series]
        for name, f in (("mom", T.MOM), ("roc", T.ROC)):
            yield name + s, [f(C, q) for q in ((9, 10, 14) if s == "" else (p,))]
        for name, f in (("ema", T.EMA), ("sma", T.SMA), ("dema", T.DEMA)):
            yield name + s, [f(C, q) for q in usual]
        yield "correl_hl" + s, [T.CORREL(H, L, q) for q in ((5,) + usual)]
    yield from zip(("macd_macd", "macd_signal", "macd_hist"), ([x] for x in T.MACD(C, 12, 26, 9)))
    yield from zip(("bollinger_bands_upper", "bollinger_bands_middle", "bollinger_bands_lower"), ([x] for x in T.BBANDS(C, 20, 2.0, 2.0)))
    for name, f in (("ppo", T.PPO), ("apo", T.APO)):
        yield name, [f(C, a, b, kind) for a, b in ((12, 26), (10, 20)) for kind in (0, 1)]
    yield from (("bop", [T.BOP(O, H, L, C)]), ("natr", [T.NATR(H, L, C, 14)]), ("ultosc", [T.ULTOSC(H, L, C, 7, 14, 28)]), ("sar", [T.SAR(H, L, 0.02, 0.2)]),
                ("medprice", [T.MEDPRICE(H, L)]), ("wclprice", [T.WCLPRICE(H, L, C)]), ("adosc", [T.ADOSC(H, L, C, V, 3, 10)]), ("midprice", [T.MIDPRICE(H, L, 14)]))
    yield "trix", [f * T.TRIX(C, p) for p in (14, 15, 18, 30) for f in (1, 100)]
    for name, f in (("rocp", T.ROCP), ("rocr", T.ROCR), ("kama", T.KAMA), ("tema", T.TEMA), ("trima", T.TRIMA), ("wma", T.WMA), ("midpoint", T.MIDPOINT), ("tsf", T.TSF),
                    ("linearreg_angle", T.LINEARREG_ANGLE), ("linearreg_intercept", T.LINEARREG_INTERCEPT), ("linearreg_slope", T.LINEARREG_SLOPE)):
        yield name, [f(C, p) for p in (9, 10, 14, 20, 30)]
    for name, f in (("stddev", T.STDDEV), ("var", T.VAR)):
        yield name, [f(C, p, 1) for p in (5, 14, 20)]
    yield from zip(("stochf_k", "stochf_d"), ([x] for x in T.STOCHF(H, L, C, 5, 3, 0)))
    yield from zip(("mama_mama", "mama_fama"), ([x] for x in T.MAMA(C, 0.5, 0.05)))


def main(data, source):
    table, (ms, *prices) = Table(data), minutes(source)
    minute = pd.DataFrame(dict(zip(("open", "high", "low", "close"), prices)), index=pd.to_datetime(ms, unit="ms"))
    rows = []
    for tf, width in WIDTH.items():
        bars, start, closed = table.candles(tf)
        again = minute.resample(f"{width}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        both, i, j = np.intersect1d(start, again.index.as_unit("ms").asi8, return_indices=True)
        print(f"{tf}: {len(start):,} candles, {len(both):,} made again from minutes by pandas, largest difference {np.abs(np.stack(bars[:4], 1)[i] - again.to_numpy()[j]).max() / PIP:.4f} pip")
        q = np.flatnonzero((closed > 12_000) & (closed < len(start) - 2) & np.isfinite(table.last))
        for name, options in specs(*bars):
            column = table.row.get(f"{tf}|{name}")
            if column is None:
                continue
            mine, fits = table.ours(f"{tf}|{name}")[q], []
            for series in options:
                fit = []
                for off in (-1, 0, 1):
                    y = series[closed[q] + off]
                    y = (table.last[q] - y) / PIP if column in table.levels else y
                    good = np.isfinite(mine) & np.isfinite(y)
                    fit.append(np.mean(np.abs(mine[good] - y[good]) <= 2e-3 * np.std(mine[good])))
                    if off == 0:
                        near = np.corrcoef(mine[good], y[good])[0, 1]
                fits.append((*fit, near))
            rows.append((tf, name.split("_7")[0].split("_21")[0].split("_50")[0].split("_100")[0].split("_200")[0], *max(fits, key=lambda f: f[1])))
    r = pd.DataFrame(rows, columns=["chart", "name", "candle before", "last closed", "candle that starts now", "correlation"])
    same = r["last closed"] > 0.99
    print(f"{len(r)} columns of {r['name'].nunique()} classic indicators; {same.sum()} equal TA-Lib at more than 99% of the moments")
    late = r["last closed"] < r[["candle before", "candle that starts now"]].max(axis=1)
    print("a candle other than the last closed one fits better:", sorted(set(r.loc[late, "name"])) or "never")
    print(r[~same].groupby("name")[["last closed", "correlation"]].agg(["size", "min"]).round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
