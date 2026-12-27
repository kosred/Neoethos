"""PR 62. Standalone paired margin test, public historical inputs only.
Python 3.11+, no downloads. Run python3 -I hourly_carry.py in a dedicated
input directory. Never use mixed or sealed files. Use UTC Binance public
klines from 2020-09-07 through 2024-12-30 00:00 open, inclusive. For each
of BTC and ETH vs USDT, store contiguous JSON arrays (at most 1500 rows
per chunk, 1000 spot), named <kind><coin>_<first_ms>_1h.json. M = USDT
perp mark [time_ms,open,high,low,close], S = spot [time_ms,open], P =
perp trade [time_ms,open]. For missing spot hours use [time_ms,null],
never interpolate. Count unavailable orders and retry the next eligible check. For flagged hours and low bounds (start ms 1609711200000, 1609714800000,
1657987200000, 1673654400000, 1698098400000)
supply M<coin>_<hour_ms>_1m.json with 60 mark candles in the same format.
For funding use F{BTC,ETH}USDT0..5.json and for EUR conversion SEURUSDT0..2
.json per c05cede carry_replica.py, with the original 4f3bd175 manifest.csv.
Supply M{BTC,ETH}USDT0..5.json (8h klines from c05cede) for the paired
sensitivity that substitutes 8h opens on 8h boundaries. Missing payment
marks use the corresponding slot open. Rates stamped after a decision
apply to the new size. Same-open fills, no execution delay, cross margin
for shorts only. Each change pays .65% spot and .10% perp. Hypothetical
minimum 10 USDT per leg, steps .001 except BTC .0001 in the USDT scenario.
EUR conversion costs .65% each way. Charges and withdrawals at month
boundaries including the last stub. Draw only free cash above 50% initial
margin before trading, release all funds at terminal. No taxes or yield.
Daily NAV drawdown includes withdrawals. 2% annual inflation is illustrative.
35.5% selects extra minute diagnostics only. It is not a trading threshold.
All price/rate fields numeric, UTC ms timestamps integer. Files dedicated
to pre-2025. No dependence on engine, broker, signal optimization or cash
injections. A detected maintenance hit terminates the safety test without
estimating fills or returns after it. An unresolved interval cannot pass.
"""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import floor, fsum, isclose, isfinite
from pathlib import Path
from statistics import median

H = 3600000
START = 1599436800000
N = 225*7*24
END = START+N*H
COINS = ("BTC","ETH")
FEE = .0065
LIMIT = .25

def stamp(t):
    return datetime.fromtimestamp(t/1000,timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_bytes())

def check(x,t,mark):
    if (len(x)!=(5 if mark else 2) or x[0]!=t or
            not all(isfinite(p) and p>0 for p in x[1:])):
        raise ValueError(("bad row",t))
    if mark and not x[3]<=min(x[1],x[4])<=max(x[1],x[4])<=x[2]:
        raise ValueError(("bad range",t))

def hourly(kind,s):
    data=[]
    while len(data)<=N:
        a=read(f"{kind}{s}_{START+H*len(data)}_1h.json")
        if not a or len(data)+len(a)>N+1: raise ValueError("chunk")
        for x in a:
            if not (kind=="S" and x==[START+H*len(data),None]):
                check(x,START+H*len(data),kind=="M")
            data.append(x)
    return data

def inputs():
    with open("manifest.csv",newline="") as f:
        hashes={s:h for k,s,n,a,b,h in list(csv.reader(f))[1:] if k=="funding"}
    fx={t:o for i in range(3) for t,o,*_ in read(f"SEURUSDT{i}.json")}
    assert all(0<fx[t]<10 for t in range(START,END+1,24*H))
    fund={}
    for s in COINS:
        rows=[x for i in range(6) for x in read(f"F{s}USDT{i}.json")]
        raw="\n".join(f"{t},{float(r)!r}" for t,r,p in rows)
        if sha256(raw.encode()).hexdigest()!=hashes[s+"USDT"]:
            raise ValueError("funding hash")
        for t,r,p in rows:
            slot=t-t%(8*H)
            if START<=slot<=END:
                if (slot,s) in fund or t-slot>=1000 or not isfinite(p) or p<0:
                    raise ValueError("payment")
                fund[slot,s]=(t,float(r),p)
    assert len(fund)==2*(N//8+1)
    data={(k,s):hourly(k,s) for k in "MSP" for s in COINS}
    print("hourly rows",sum(map(len,data.values())))
    for k in data:
        print(k,sha256(json.dumps(data[k],separators=(",",":")).encode()).hexdigest())
    return fx,fund,data

def dot(q,p):
    return fsum(x*y for x,y in zip(q,p,strict=True))

def margin(reserve,q,marks):
    n=dot(q,marks)
    return reserve/n-1 if n else float("inf")

def bound(reserve,q,highs):
    # Both shorts have nonnegative absolute size. Simultaneous highs
    # maximize liability, even when they occur at different times.
    if min(q)<0: raise ValueError("short quantities")
    return margin(reserve,q,highs)

def refine(t,reserve,q,data):
    a=[read(f"M{s}_{t}_1m.json") for s in COINS]
    for s,rows in zip(COINS,a):
        if len(rows)!=60: raise ValueError("incomplete minute marks")
        for j,x in enumerate(rows): check(x,t+j*60000,True)
        hr=data["M",s][(t-START)//H]
        if max(x[2] for x in rows)>hr[2]+1e-8: raise ValueError("mark high mismatch")
    low=observed=float("inf")
    for x,y in zip(*a):
        m=margin(reserve,q,(x[1],y[1]))
        low=min(low,bound(reserve,q,(x[2],y[2])))
        observed=min(observed,m)
        if m<=LIMIT: return "HIT",x[0],m,observed
    return ("BOUNDED" if low>LIMIT else "UNRESOLVED"),t,low,observed

def adjust(nav,reserve,q,m,s,p,step,terminal):
    lots=[0 if terminal else floor(nav/3/max(a,b)/u) for a,b,u in zip(s,p,step)]
    skips=0
    for j in range(2):
        delta=abs(lots[j]*step[j]-q[j])
        if delta and delta*min(s[j],p[j])<10:
            if terminal: raise ValueError("exit below minimum")
            skips+=1
            lots[j]=round(q[j]/step[j])
    for _ in range(1000):
        target=tuple(n*u for n,u in zip(lots,step))
        delta=[a-b for a,b in zip(target,q)]
        charges=fsum(abs(d)*(FEE*a+.001*b) for d,a,b in zip(delta,s,p))
        # Reserve = margin cash plus mark liability. Spot held outside.
        nxt=reserve+fsum(d*(b-a) for d,a,b in zip(delta,s,p))-charges
        if nxt>=1.5*dot(target,m):
            assert all(d==0 or abs(d)*min(a,b)>=10 for d,a,b in zip(delta,s,p))
            newnav=nxt-dot(target,m)+dot(target,s)
            assert isclose(newnav,nav-charges+fsum(d*(b-c) for d,b,c in zip(delta,p,m)))
            assert dot(target,m)+dot(target,s)<=2*newnav
            return nxt,target,charges,skips
        j=max(range(2),key=lambda j:target[j]*m[j])
        lots[j]-=1
        if lots[j]<0: raise ValueError("no feasible size")
        while lots[j] and 0<abs(lots[j]*step[j]-q[j])*min(s[j],p[j])<10:
            lots[j]-=1
    raise ValueError("sizing failed")

def replay(inp,initial,clock,overhead=0,request=0,eur=True,btc=.001,legacy=None):
    fx,fund,data=inp
    reserve=initial*fx[START]*(1-FEE) if eur else initial
    q=(0.,0.)
    prev=initial
    fees=credit=paid=asked=0.
    trades=skipped=missed=gaps=inactive=0
    active=False
    underpaid=0
    pnl=[]
    peak=initial
    dd=peakday=age=0
    worst=(float("inf"),)
    lowest_open=float("inf")
    flags=[]
    sampled=unexamined=float("inf")
    refined=0
    for i in range(N+1):
        t=START+i*H
        terminal=i==N
        dt=datetime.fromtimestamp(t/1000,timezone.utc)
        midnight=not dt.hour
        rate=fx[t] if eur and midnight else 1.
        conversion=(1-FEE)/rate if eur else 1.
        m=tuple(data["M",s][i][1] for s in COINS)
        if legacy and i%8==0:
            m=tuple(legacy[s,t] for s in COINS)
        high=tuple(data["M",s][i][2] for s in COINS)
        high=tuple(max(a,b) for a,b in zip(m,high))
        spot=tuple(data["S",s][i][1] for s in COINS)
        perp=tuple(data["P",s][i][1] for s in COINS)
        gaps+=None in spot
        def payment(after):
            if i%8: return 0.
            return fsum(q[j]*r*(p or (legacy[s,t] if legacy else m[j])) for j,s in enumerate(COINS)
                        for when,r,p in [fund[t,s]] if (when>t)==after)
        if margin(reserve,q,m)<=LIMIT:
            return dict(status="HIT at open",time=stamp(t),margin=margin(reserve,q,m))
        lowest_open=min(lowest_open,margin(reserve,q,m))
        income=payment(False)
        reserve+=income
        credit+=income
        due=midnight and (dt.day==1 or terminal)
        draw=0.
        if due:
            reserve-=overhead/conversion
            asked+=request
            if not terminal:
                draw=min(request,max(0.,reserve-1.5*dot(q,m))*conversion)
                reserve-=draw/conversion
                paid+=draw
        ratio=margin(reserve,q,m)
        lowest_open=min(lowest_open,ratio)
        if ratio<=LIMIT:
            return dict(status="HIT after cash flow",time=stamp(t),margin=ratio)
        monthly=midnight and dt.weekday()==0 and dt.day<=7
        if terminal or monthly or (i%clock==0 and ratio<.40):
            if None in spot:
                missed+=1
                if terminal or monthly: raise ValueError("unavailable scheduled trade")
            else:
                nav=reserve-dot(q,m)+dot(q,spot)
                reserve,q,cost,skip=adjust(nav,reserve,q,m,spot,perp,(btc,.001),terminal)
                fees+=cost
                skipped+=skip
                trades+=cost>0
        if midnight:
            if None in spot: raise ValueError("unpriced daily NAV")
            nav=(reserve-dot(q,m)+dot(q,spot))*conversion
            if terminal:
                draw=min(request,nav)
                nav-=draw
                paid+=draw
            if due:
                underpaid+=draw+1e-8<request
                pnl.append(nav-prev+draw)
                prev=nav
                inactive+=not active
                active=False
            if nav>=peak: peak,peakday=nav,i//24
            dd=max(dd,1-nav/peak)
            age=max(age,i//24-peakday)
        if terminal: break
        active|=any(q)
        income=payment(True)
        # Enclose both sides of any payment a few ms after the open.
        safe_reserve=min(reserve,reserve+income)
        reserve+=income
        credit+=income
        low=bound(safe_reserve,q,high)
        worst=min(worst,(low,t,safe_reserve,q))
        # Refine only where necessary. Even if both highs occur at the
        # same instant the other hours cannot have lower sampled margins
        # when the smallest observed ratio is below every unexamined bound.
        if low<=LIMIT or (clock==1 and overhead==0 and request==0 and low<=.355):
            status,when,x,sample=refine(t,reserve,q,data)
            refined+=1
            sampled=min(sampled,sample)
            if status=="HIT":
                return dict(status=status,time=stamp(when),margin=x,q=q,reserve=reserve,
                            earlier_unresolved=flags)
            if status!="BOUNDED" or income>0 and low<=LIMIT:
                flags.append(t)
        else:
            unexamined=min(unexamined,low)
    assert not any(q) and len(pnl)==52 and isclose(initial+fsum(pnl)-paid,nav)
    return dict(status="CHECK" if flags else "BOUNDED",flags=flags,refined=refined,
                minute_min=sampled if sampled<unexamined else None,
                worst=worst,min_open=lowest_open,gaps=gaps,missed=missed,
                trades=trades,skipped=skipped,fees_usdt=fees,funding_usdt=credit,
                end=nav,real_at_2pct=nav/1.02**(N/24/365),median=median(pnl),
                negative=sum(x<0 for x in pnl),inactive=inactive,worst_month=min(pnl),
                net=fsum(pnl),underpaid=underpaid,requested=asked,paid=paid,shortfall=asked-paid,dd_including_draws=dd,
                max_days_below_peak=age,unrecovered_days=N//24-peakday)


def checks():
    # Tight worst-case lower bound, including simultaneous peaks.
    q=(.1,.2)
    for x in range(10,21):
        for y in range(20,41):
            assert margin(12.5,q,(x,y))>=bound(12.5,q,(20,40))
    assert bound(12.5,q,(20,40))==LIMIT
    try:
        check([0,5,4,3,4],0,True)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid mark high")
    prices=(100.,100.)
    r,q,fees,_=adjust(300.,300.,(0.,0.),prices,prices,prices,(.001,.001),False)
    assert margin(r,q,prices)>=.50 and fees>0
    z,q,f,_=adjust(r,r,q,prices,prices,prices,(.001,.001),True)
    assert isclose(z,300-fees-f) and q==(0.,0.)
    assert adjust(25.,25.,q,prices,prices,prices,(.001,.001),False)[3]==2

if __name__=="__main__":
    checks()
    inp=inputs()
    legacy={(s,t):o for s in COINS for i in range(6) for t,o,*_ in read(f"M{s}USDT{i}.json")}
    for s in COINS:
        print("8h vs 1h open mismatches",s,sum(legacy[s,t]!=inp[2]["M",s][(t-START)//H][1]
              for t in range(START,END+1,8*H)))
    for n in (1000,10000):
        for label,old in [("1h",None),("8h anchors",legacy)]:
            for period in (24,1):
                r=replay(inp,n,period,legacy=old)
                print("EUR",label,n,period,r)
                if period==24 and n==1000:
                    assert r["status"]=="HIT"
                    assert r["time"]==stamp(1609717140000 if old else 1609717320000)
                else:
                    assert r["status"]=="BOUNDED" and r["worst"][0]>LIMIT
                    assert r["gaps"]==20 and r["missed"]==0
        r=replay(inp,n,1,eur=False,btc=.0001)
        print("USDT",n,r)
        assert r["status"]=="BOUNDED" and r["worst"][0]>LIMIT
    for w in (0,10):
        r=replay(inp,1000,1,5,w)
        print("EUR overhead,draw",5,w,r)
        assert r["requested"]==52*w and r["negative"]==23
        if w:
            assert round(r["end"],2)==761.84 and round(r["shortfall"],2)==97.03
