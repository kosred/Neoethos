"""PR #62. Independent HistData EURUSD M1 Bid check of 86477ef2.
Python 3.11+, numpy, pandas, system tzdata. No broker or network.
No arguments: fixtures only. Otherwise supply directory of 2012.zip through
2024.zip and the CSV manifest. Integer tenths of a pip for barrier decisions.
"""
import csv
import hashlib
import io
import sys
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd


def schedule():
    london = ZoneInfo("Europe/London")
    d = date(2012, 1, 2)
    while d <= date(2024, 12, 31):
        if d.weekday() < 5:
            start = int(datetime(d.year, d.month, d.day, 7, tzinfo=london).timestamp()) // 60
            for offset in range(0, 780, 15):
                yield (start + offset, min(60, 780-offset), d.toordinal(), 420+offset)
        d += timedelta(days=1)


def settle(rows, start, duration, side, entry):
    # rows in signed-independent price units, ordered from first available bar.
    # Return gross tenths, class, shared bar, gap, first available minute.
    if not rows or rows[0][0] != start:
        return None, "missing", False, False, None
    for step, (minute, op, hi, lo, cl) in enumerate(rows):
        jump = (op-entry)*side
        gap = minute != start+step
        if gap or jump >= 80 or jump <= -50:
            kind = "win" if jump >= 80 else "loss" if jump <= -50 else "time"
            return min(jump, 80), kind, False, gap, minute+1
        a, b = (hi-entry)*side, (lo-entry)*side
        if min(a, b) <= -50:
            return -50, "loss", max(a, b) >= 80, False, minute+1
        if max(a, b) >= 80:
            return 80, "win", False, False, minute+1
        if step+1 == duration:
            return (cl-entry)*side, "time", False, False, minute+1
    return None, "open", False, False, None


def tests():
    def quiet(n):
        return [(i, 0, 10, -10, 0) for i in range(n)]
    down = quiet(2)+[(5,-90,90,-90,80)]
    cases = [
        (quiet(2)+[(5,20,90,10,80)],1,0,(20,"time",False,True,6)),
        (quiet(50)+[(70,120,130,110,120)],1,0,(80,"win",False,True,71)),
        (down,1,0,(-90,"loss",False,True,6)),
        (down,-1,0,(80,"win",False,True,6)),
        (quiet(59)+[(59,0,40,0,30)],1,0,(30,"time",False,False,60)),
        (quiet(30),1,0,(None,"open",False,False,None)),
        (quiet(1)+[(1,0,90,-60,0)],1,0,(-50,"loss",True,False,2)),
        (quiet(60),1,60,(-60,"loss",False,False,1)),
        (quiet(3)[1:],1,0,(None,"missing",False,False,None))]
    for rows, side, entry, expected in cases:
        got = settle(rows,0,60,side,entry)
        assert got == expected, (got, expected)
    s = np.array(list(schedule()))
    assert len(s) == 176384 and np.all(np.diff(s[:,0])>0)
    print("9/9 fixtures, scheduled",len(s), "development / replay",
          np.bincount((s[:,2]>=date(2020,1,1).toordinal()).astype(int)))
    t = s[0,0]
    m = np.arange(t-62,t+61)
    px = 100000+np.arange(len(m))
    z = sample(np.column_stack([m,px,px+1,px-1,px]),s[:1])
    assert np.allclose(z[1][0,:8],[.6,.5,1.6,1.5,3.1,3,6.1,6])
    assert z[2][0,6]==5.9 and np.allclose(z[3],[[5.9,-5.]])
    assert z[5][0,0]==t+60
    return s


def load_years(folder, manifest, years):
    series = []
    for year in years:
        name = f"DAT_ASCII_EURUSD_M1_{year}.csv"
        with zipfile.ZipFile(Path(folder)/f"{year}.zip") as z:
            data = z.read(name)
        if hashlib.sha256(data).hexdigest() != manifest[name]:
            raise ValueError(f"source mismatch {year}")
        frame = pd.read_csv(io.BytesIO(data), sep=";", header=None, usecols=range(5))
        utc = pd.to_datetime(frame[0],format="%Y%m%d %H%M%S")+pd.Timedelta(hours=5)
        if (utc.dt.year != year).any() or utc.dt.second.any():
            raise ValueError(year)
        px = frame.iloc[:,1:].to_numpy()*100000
        if not np.allclose(px,np.rint(px),rtol=0,atol=1e-6) or not (px>0).all():
            raise ValueError("unexpected tick or price")
        m = utc.to_numpy(dtype="datetime64[m]").astype(np.int64)
        series.append(np.column_stack((m,np.rint(px).astype(np.int64))))
    bars = np.vstack(series)
    bars = bars[np.argsort(bars[:,0],kind="stable")]
    dup = np.diff(bars[:,0])==0
    assert np.all(bars[:-1][dup] == bars[1:][dup])
    bars = bars[np.r_[True,~dup]]
    assert (np.diff(bars[:,0])>0).all()
    assert (bars[:,2]==bars[:,1:].max(1)).all() and (bars[:,3]==bars[:,1:].min(1)).all()
    print("minutes",len(bars),"duplicates",dup.sum())
    return bars


def sample(bars,s):
    t, length, days, clock = s.T
    m, op, hi, lo, cl = bars.T
    k = np.searchsorted(m,t-62)
    ready = k+60 < len(m)
    k = k.clip(max=len(m)-61)
    ready &= (m[k]==t-62) & (m[k+60]==t-2)
    s, k = s[ready], k[ready]
    even, odd = [], []
    for w in (5,15,30,60):
        start = k+61-w
        view = np.lib.stride_tricks.sliding_window_view
        high = view(hi,w)[start].max(1)
        low = view(lo,w)[start].min(1)
        width = high-low
        travel = np.abs(np.diff(view(cl,w+1)[start-1],axis=1)).sum(1)
        close = cl[k+60]
        even.extend([width/10,travel/10])
        odd.extend([(close-op[start])/10,(2*close-high-low)/np.maximum(width,1)])
    for phase in (s[:,3]/1440, ((s[:,2]-1)%7)/7):
        even.extend([np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)])
    # Precompute both labels. Signal calculation never sees the entry mask.
    prices = np.full((len(s),2),np.nan)
    flags = np.zeros((len(s),2,3),bool)
    free = np.full((len(s),2),np.inf)
    entered = np.zeros(len(s),bool)
    digest = hashlib.sha256()
    for i, j in enumerate(np.searchsorted(m,s[:,0])):
        start, span = map(int,s[i,:2])
        rows = bars[j:j+span].tolist()
        if not rows or rows[0][0]!=start:
            continue
        entered[i] = True
        for col, sign in enumerate((1,-1)):
            value, kind, tie, gap, when = settle(rows,start,span,sign,rows[0][1])
            digest.update(f"{start},{sign},{value},{kind},{int(tie)},{int(gap)},{when}\n".encode())
            if value is not None:
                prices[i,col] = value/10
                flags[i,col] = kind=="win",tie,gap
                free[i,col] = when
    print("ready, entered, unresolved, label sha256",len(s),entered.sum(),
          (entered & ~np.isfinite(prices).all(1)).sum(),digest.hexdigest())
    return s,np.column_stack(even),np.column_stack(odd),prices,flags,free,entered


def matched(s, even, odd, flags, valid):
    # Descriptive only. Each case gets one vote, averaging all qualifying controls.
    event = flags[:,:,0].any(1)
    key = s[:,2]*1440+s[:,3]
    target = np.flatnonzero(valid & event)
    def contrast(idx, control, features, strata=None):
        total = np.zeros_like(features[idx],dtype=float)
        n = np.zeros(len(idx),int)
        for weeks in range(-8,9):
            if weeks == 0:
                continue
            want = key[idx]+weeks*10080
            j = np.searchsorted(key,want).clip(max=len(key)-1)
            use = control[j] & (key[j]==want)
            if strata is not None:
                use &= strata[idx]==strata[j]
            n += use
            total[use] += features[j[use]]
        ok = n>0
        delta = features[idx[ok]]-total[ok]/n[ok,None]
        print("matched",ok.sum(),"of",len(idx),"mean paired differences",delta.mean(0).round(5))
    print("event vs neither: range, travel in pips at 5/15/30/60")
    contrast(target,valid & ~event,even[:,:8])
    print("up vs down: move in pips, location at 5/15/30/60, same whole pip 60m range")
    contrast(np.flatnonzero(valid & flags[:,0,0]),valid & flags[:,1,0],odd,
             np.floor(even[:,6]))


def design(e,o,scales):
    mean,std,rms = scales
    z = o/rms
    pairs = ((e-mean)/std)[:,:,None]*z[:,None,:]
    return np.column_stack((z,pairs.reshape(len(z),-1)))


def analyze(sample_data, days, model=None):
    s,e,o,p,flags,free,entered = sample_data
    valid = np.isfinite(p).all(1)
    assert not np.any(flags[:,0,0] & flags[:,1,0])
    matched(s,e,o,flags,valid)
    if model is None:
        scales = e[valid].mean(0),e[valid].std(0),np.sqrt(np.mean(o[valid]**2,axis=0))
        x = design(e[valid],o[valid],scales)
        y = (p[valid,0]-p[valid,1])/2
        beta = np.linalg.solve(x.T@x/len(x)+.1*np.eye(x.shape[1]), x.T@y/len(x))
        model = scales,beta,np.percentile(abs(x@beta),90)
        print("frozen p90",model[2])
    scales,beta,cut = model
    score = design(e,o,scales)@beta
    if days[0]>=date(2020,1,1).toordinal():
        idx = valid & flags[:,:,0].any(1)
        _, code = np.unique(s[idx,2],return_inverse=True)
        signed = np.column_stack((o[idx],score[idx]))*np.where(flags[idx,0,0],1,-1)[:,None]
        cluster = np.zeros((code.max()+1,9))
        np.add.at(cluster,code,signed)
        norms = np.linalg.norm(cluster,axis=0)
        if (norms>0).all():
            unit = cluster/norms
            obs = abs(unit.sum(axis=0))
            flips = np.random.default_rng(1).choice([-1.,1.],size=(2000,len(unit)))
            ref = abs(flips@unit).max(axis=1)
            print("replay max-adjusted p (8 odd inputs, score)",
                  (1+(ref[:,None]>=obs).sum(axis=0))/2001)
    signal = np.abs(score)>cut
    take = signal & entered
    row = np.arange(len(s)),(score<0).astype(int)
    gross,win,tie,gap = p[row],*flags[row].T
    event = flags[:,:,0].any(1)
    print("base events",event[valid].sum(),valid.sum(),"signals",signal.sum(),
          "no entry",(signal & ~entered).sum(),"all entered",take.sum(),
          "events",(event & take).sum(),"right",(take & win).sum(),
          "ties",(take & tie).sum(),"gaps",(take & gap).sum())
    wrong = take & event & ~win
    if wrong.any() and (take & event).any():
        loss = -gross[wrong].mean()
        h = (loss + (take.sum()-gross[take & ~event].sum())/(take & event).sum())/(8+loss)
        print("conditional accuracy",win[take & event].mean(),"break-even",h)
    flat = np.zeros(len(s),bool)
    until = -np.inf
    done = free[row]
    for i in np.flatnonzero(take):
        if s[i,0]>=until:
            flat[i] = True
            until = done[i]
    print("diagnostic mean net",np.mean(gross[take]-1))
    if not flat.any() or not np.isfinite(gross[flat]).all():
        print("INVALID")
        return model
    split = date(2022,7,1) if days[0]>=date(2020,1,1).toordinal() else date(2016,1,1)
    daily = np.bincount(np.searchsorted(days,s[flat,2]),gross[flat]-1,minlength=len(days))
    halves = days < split.toordinal()
    # Bartlett HAC lag 4 via full 5-day moving sums with zero padding.
    sums = np.convolve(daily-daily.mean(),np.ones(5))
    denom = np.linalg.norm(sums)/np.sqrt(5)
    stat = daily.sum()/denom if denom>0 else 0.
    print("flat trades",flat.sum(),"net total",daily.sum(),"per trade",daily.sum()/flat.sum(),
          "per weekday",daily.mean(),"t",stat,"half totals",daily[halves].sum(),daily[~halves].sum(),
          "ties, gaps",tie[flat].sum(),gap[flat].sum(),"adverse total",
          (np.where(gap,np.minimum(gross,-5),gross)[flat]-1).sum())
    print("feed gate",bool(stat>=2.5 and daily.sum()>0 and daily[halves].sum()>0 and daily[~halves].sum()>0))
    return model


if __name__ == "__main__":
    schedule_rows = tests()
    if len(sys.argv)>1:
        with open(sys.argv[2],newline="") as f:
            manifest = {r["file"]:r["uncompressed_sha256"] for r in csv.DictReader(f)}
        model = None
        for start,end in [(2012,2020),(2020,2025)]:
            print(start,end-1)
            day = schedule_rows[:,2]
            subset = schedule_rows[(day>=date(start,1,1).toordinal()) & (day<date(end,1,1).toordinal())]
            model = analyze(sample(load_years(sys.argv[1],manifest,range(start,end)),subset),
                            np.unique(subset[:,2]),model)
