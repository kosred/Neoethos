"""From-zero model: every hour, all 13 pairs pooled, predict the next h hours' move from clock,
calendar and recent price only. Walk-forward by year (train strictly on earlier years), time exit,
no stops. Trades that touch the 17:00 New York rollover or a weekend are excluded. 2025+ never used."""
import datetime as dt, collections, pathlib, sys
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, vortex
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from m1_bars import athens

H = int(sys.argv[1])
THIN = {17, 18, 19, 20}  # New York hours with wide spreads that bid-only bars do not show
UTC, NY, LON = dt.timezone.utc, ZoneInfo("America/New_York"), ZoneInfo("Europe/London")
COST = {"EURUSD": 1.0, "GBPUSD": 1.4, "AUDUSD": 1.2, "NZDUSD": 1.6, "USDJPY": 1.1, "USDCHF": 1.35, "USDCAD": 1.45,
        "EURGBP": 1.4, "EURJPY": 1.5, "GBPJPY": 2.2, "EURCHF": 1.7, "EURAUD": 2.2, "EURCAD": 2.2}

def gotobi(d):
    for ahead in range(3):
        x = d + dt.timedelta(ahead)
        if x.day % 5 == 0 and (ahead == 0 or all((d + dt.timedelta(i)).weekday() >= 5 for i in range(1, ahead + 1))):
            return True
    return False

def load(sym):
    root = "/home/claude/data/x" if sym == "EURUSD" else f"/home/claude/data/syms/{sym}/x"
    t = vortex.open(f"{root}/symbol={sym}/timeframe=H1/data.vortex").to_arrow().read_all()
    ms = t["timestamp"].to_numpy().astype(np.int64)
    op = t["open"].to_numpy().astype(float)
    cl = t["close"].to_numpy().astype(float)
    hi, lo = t["high"].to_numpy().astype(float), t["low"].to_numpy().astype(float)
    keep = (ms < 1735689600000) & (np.minimum(lo, cl) > 0) & (op > 0)
    ms, op, cl, hi, lo = (v[keep] for v in (ms, op, cl, hi, lo))
    gaps = np.nonzero(np.diff(ms) > 30 * 3600 * 1000)[0]
    opens = collections.Counter(dt.datetime.fromtimestamp(ms[i + 1] / 1000, UTC).strftime("%a") for i in gaps)
    if opens.most_common(1)[0][0] == "Mon":  # broker clock = Europe/Athens (EU daylight saving)
        stamp = pd.to_datetime(athens(ms), unit="ms")
        utc = stamp.tz_localize("Europe/Athens", ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
        ms = utc.tz_localize(None).astype("datetime64[ms]").astype(np.int64)
        ok = ~((ms >= 1416873600000) & (ms < 1420070400000))
        ms, op, cl, hi, lo = (v[ok] for v in (ms, op, cl, hi, lo))
    order = np.argsort(ms, kind="stable")
    return pd.DataFrame({"open": op[order], "high": hi[order], "low": lo[order], "close": cl[order]},
                        index=pd.to_datetime(ms[order], unit="ms", utc=True))

frames = []
for pid, (sym, cost) in enumerate(COST.items()):
    d = load(sym)
    d = d[~d.index.duplicated()]
    pip = 0.01 if sym.endswith("JPY") else 0.0001
    move = d.close.diff() / pip
    vol = move.abs().rolling(480, min_periods=200).mean().shift(1)  # typical 1h move, past 20 days
    day_vol = move.abs().rolling(24, min_periods=12).mean().shift(1)
    lon, ny = d.index.tz_convert(LON), d.index.tz_convert(NY)
    tok = d.index + pd.Timedelta(hours=9)
    f = pd.DataFrame(index=d.index)
    f["pair"] = pid
    f["hour_london"], f["hour_ny"] = lon.hour, ny.hour
    f["weekday"] = lon.dayofweek
    f["dom"] = tok.day
    f["month_end"] = (lon + pd.offsets.BMonthEnd(0)).normalize().tz_localize(None) - lon.normalize().tz_localize(None)
    f["month_end"] = f["month_end"].dt.days
    cache = {}
    f["gotobi"] = [cache.setdefault(x, gotobi(x)) for x in tok.date]
    for n in (1, 2, 4, 8, 24, 120):
        f[f"ret{n}"] = (d.open - d.open.shift(n)) / pip / vol / np.sqrt(n)
    hi24, lo24 = d.high.rolling(24).max().shift(1), d.low.rolling(24).min().shift(1)
    f["place24"] = (d.open - lo24) / (hi24 - lo24)
    f["vol_ratio"] = day_vol / vol
    exit_time = d.index + pd.Timedelta(hours=H)
    exit_price = d.open.reindex(exit_time).to_numpy()
    f["target_pips"] = (exit_price - d.open.to_numpy()) / pip
    f["vol"] = vol
    ex_ny = exit_time.tz_convert(NY)
    touches = np.zeros(len(d), bool)
    for k in range(H + 1):
        touches |= (d.index + pd.Timedelta(hours=k)).tz_convert(NY).hour == 17
    touches |= np.isin(d.index.tz_convert(NY).hour, list(THIN)) | np.isin(ex_ny.hour, list(THIN))
    f = f[~touches]
    f["cost"] = cost
    frames.append(f.dropna(subset=["target_pips", "vol", "ret120", "place24"]))
data = pd.concat(frames).sort_index(kind="stable")
data["y"] = (data.target_pips / data.vol / np.sqrt(H)).clip(-5, 5)
feats = ["pair", "hour_london", "hour_ny", "weekday", "dom", "month_end", "gotobi",
         "ret1", "ret2", "ret4", "ret8", "ret24", "ret120", "place24", "vol_ratio"]
print(f"horizon {H}h | rows {len(data):,} | pairs {data['pair'].nunique()}")

out = []
years = data.index.year
for test in range(2016, 2025):
    train, evald = data[years < test], data[years == test]
    model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=1000, l2_regularization=2.0, early_stopping=False)
    model.fit(train[feats], train.y)
    e = evald[["pair", "target_pips", "cost", "vol"]].copy()
    e["pred_pips"] = model.predict(evald[feats]) * e.vol * np.sqrt(H)
    out.append(e)
    print(test, "done", flush=True)
res = pd.concat(out)
res.to_pickle(f"panel_pred_h{H}.pkl")

def report(mult):
    rows = []
    for pid, g in res.groupby("pair"):
        pick = g[g.pred_pips.abs() > mult * g.cost]
        free_at = pd.Timestamp("1970-01-01", tz="UTC")
        step = pd.Timedelta(hours=H)
        for t, p, target, cost in zip(pick.index, pick.pred_pips, pick.target_pips, pick.cost):
            if t >= free_at:  # one position per pair at a time
                rows.append((t, pid, np.sign(p) * target, np.sign(p) * target - cost))
                free_at = t + step
    r = pd.DataFrame(rows, columns=["t", "pair", "gross", "net"])
    print(f"\ntrade only when predicted move > {mult} x cost: {len(r):,} trades")
    if len(r) == 0:
        return
    r["year"] = r.t.dt.year
    daily = r.groupby(r.t.dt.date)[["gross", "net"]].sum()
    alld = pd.Index(sorted(set(res.index.date)))
    daily = daily.reindex(alld, fill_value=0)
    print(f"  per trade: gross {r.gross.mean():+.2f}  net {r.net.mean():+.2f} pips | win rate {np.mean(r.net > 0):.1%}")
    print(f"  yearly Sharpe: gross {daily.gross.mean() / daily.gross.std() * np.sqrt(252):+.2f}  net {daily.net.mean() / daily.net.std() * np.sqrt(252):+.2f}")
    y = r.groupby("year").agg(n=("net", "size"), gross=("gross", "mean"), net=("net", "sum"))
    print("  year: trades, gross/trade, net total | " + "  ".join(f"{i}: {a.n}, {a.gross:+.2f}, {a.net:+.0f}" for i, a in y.iterrows()))
    r.to_csv(f"panel_trades_h{H}_{str(mult).replace('.', '')}.csv", index=False)

for mult in (0.5, 1.0, 2.0):
    report(mult)
