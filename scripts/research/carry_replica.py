"""PR 62 independent carry audit. Standard library. No network or broker.
Place beside independent_six.py at a324a4d, run python3 -I carry_replica.py
from a clean directory containing only the dedicated input described below.

Use the 4f3bd175 manifest.csv. Fetch public Binance data ending 2024-12 UTC
ONLY. Each file is a JSON array, increasing by time. Klines use [open_ms,
open, high, low, close, quote_volume] numeric (raw fields 0,1,2,3,4,7).
For BTCUSDT and ETHUSDT use prefix P (perp 1d), S (spot 1d), M (perp
mark 8h), F ([fundingTime_ms, fundingRate, markPrice_or_0]). Add SEURUSDT
for FX. From 2020-01-01 through Dec 2024, chunk into consecutive 900-day
P/S or 330-day M/F files e.g. PBTCUSDT0.json,...2.json, FETHUSDT0.json
through 5. Older spot history 2017-08-17 through 2019 in oldBTCUSDT.json
and oldETHUSDT.json for hashes. For the other first-month names supply
P<symbol>0.json (from 2020-04-30), S<symbol>0.json (from 2020-09-06)
both through 2020-10-04. early.json maps all initial names to ordered
[fundingTime_ms, fundingRate] for Aug 31 through Oct 4 2020 inclusive.
For flagged 8h intervals at t=1609660800000 and 1609689600000
provide minute<t>.json for 480 synchronized one-minute mark bars as
[ms,BTCopen,ETHopen,BTChigh,ETHhigh,BTCclose,ETHclose]. For the latter
also provide exit<t>.json as [ms,BTCperpOpen,ETHperpOpen,BTCspotOpen,
ETHspotOpen] from one-minute traded candles and fx<t>.json [ms,EURUSDTopen]. EURUSDT starts Jan 3 2020.
Never use a mixed archive. Digest differences mean alternative data.
"""
import csv
from datetime import date, timedelta
from hashlib import sha256
import json
from math import fsum, floor, isclose
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import independent_six as ref

names = ("BTCUSDT","ETHUSDT")
ms = 86400000
t0 = 1599436800000
start = 1577836800000
stop = 1735689600000
def read(name):
    return json.loads(Path(name+".json").read_bytes())

def series(key):
    step = ms if key[0] in "PS" else ms//3
    a = [x for i in range(3 if step==ms else 6) for x in read(key+str(i))]
    first=start+2*ms if key=='SEURUSDT' else start
    if len(a)!=(stop-first)//step: raise ValueError(key)
    for i,x in enumerate(a):
        if key[0]!='F' and not (0<x[3]<=min(x[1],x[4])<=max(x[1],x[4])<=x[2]):
            raise ValueError((key,i))
        if not 0<=x[0]-first-i*step< (1000 if key[0]=="F" else 1):
            raise ValueError((key,i))
    return a

def digest(a):
    rows = ([x[0],*map(float,x[1:])] for x in a)
    return sha256("\n".join(",".join(map(repr,r)) for r in rows).encode()).hexdigest()

def prepare():
    with open("manifest.csv",newline="") as stream:
        m = {(k,s):(int(n),a,b,h) for k,s,n,a,b,h in list(csv.reader(stream))[1:]}
    pool = sorted(s for (k,s),(n,a,b,h) in m.items() if k=="perp" and
                  a<="2020-04-30" and b>="2020-09-07")
    bars, marks, events = {}, {}, {}
    for s in pool:
        for k,kind in [("P","perp"),("S","spot")]:
            key = k+s
            a = series(key) if s in names else read(key+"0")
            if s in names:
                full = read("old"+s)+a if k=="S" else a
                h = digest(full)
                print(key,len(full),h,h==m[kind,s][-1])
            for t,o,hi,lo,c,v in a:
                if t>=stop or t%ms or not 0<lo<=min(o,c)<=max(o,c)<=hi or v<0:
                    raise ValueError((key,t))
                bars[k,s,(t-t0)//ms] = o,c,v
        if s in names:
            marks[s] = {r[0]:r[1:4] for r in series("M"+s)}
            events[s] = series("F"+s)
            if digest([r[:2] for r in events[s]])!=m["funding",s][-1]:
                raise ValueError(s+" funding hash")
    ranked = ref.universe(bars,pool,0)
    assert len(ranked)==len(pool)==24
    print("first ten by volume",ranked[:10])
    return bars,marks,events,ranked

def credit(marks,events,bars,proxy=False):
    paid = {}
    for s in names:
        missing = 0
        for t,r,p in events[s]:
            d = -((t0-t)//ms)
            if not 1<=d<=ref.D: continue
            missing += not p
            mark = bars["P",s,d-1][0] if proxy else (p or marks[s][t-t%(ms//3)][0])
            paid.setdefault((s,d),[]).append(((t-t0)/1000,r,mark))
        print(s,"missing event marks",missing,"of",sum(len(paid[s,d]) for d in range(1,ref.D+1)))
    return paid

def c1(bars,events,marks):
    for proxy in (False,True):
        paid=credit(marks,events,bars,proxy)
        for stress in (False,True):
            log=ref.replay("C1",bars,paid,{},names,stress)
            m=ref.metrics(log)
            assert m["weeks"]==225
            assert isclose((1+m["A"])*(1+m["B"]),1+m["total"])
            print("C1 daily-open proxy" if proxy else "C1 mark",stress,m,
                  "CAGR",(1+m["total"])**(365/ref.D)-1,
                  "turnover/yr",fsum(row[4]/row[6] for row in log)*365/ref.D)

def c2(bars,pool):
    data=read("early")
    paid={}
    for s in pool:
        if len(data[s])!=105: raise ValueError(s)
        for i,(t,r) in enumerate(data[s]):
            if not 0<=t-(t0-7*ms+i*ms//3)<1000: raise ValueError(s)
            d=-((t0-t)//ms)
            paid.setdefault((s,d),[]).append(((t-t0)/1000,r,1.))
    # Shift event timestamps back 1ms for the inclusive comparator,
    # leaving all millisecond offsets and ordering otherwise intact.
    inc={}
    for (s,d),rows in paid.items():
        for sec,r,p in rows:
            t=round(sec*1000)-1
            inc.setdefault((s,-((-t)//ms)),[]).append((t/1000,r,p))
    old=[{},{}]
    for d in range(0,28,7):
        a,b=[ref.weights("C2",bars,rates,pool,held,d)
             for rates,held in zip([paid,inc],old)]
        old=[a,b]
        changed=sorted(s for s in pool if a.get(("S",s))!=b.get(("S",s)))
        print("C2",ref.ZERO+timedelta(days=d),[(s,ref.funding(paid,s,d),
              ref.funding(inc,s,d),a.get(("S",s),0),b.get(("S",s),0)) for s in changed])
        if d==0:
            assert all(len(data[s])==105 and data[s][21][0]==t0+2 for s in pool)
            assert changed==["EOSUSDT","ONTUSDT"] and a["S","ONTUSDT"]==b["S","EOSUSDT"]==1/15
            print("strict",list(s for k,s in a if k=="S"))

def account(bars,marks,events,overhead,request,initial=1000,monitor=True,divisor=3):
    """Separate implementability sensitivity, not the frozen C1.
    Divisor 4 is a separate lower-exposure sensitivity. Cross-margin shorts, spot held outside. At UTC opens check maintenance,
    rebalance monthly or below 40%. Use an adverse simultaneous-high bound
    over each 8h segment to flag intervals for synchronized minute checks.
    Exit both legs at next minute open if sampled margin <=25%, then stop
    and hold EUR. No liquidation penalty modeled. Unobserved hits possible.
    Withdraw only free cash above 50% before a rebalance, no forced sales
    to meet draws. On final exit all remaining cash is free.
    Hypothetical common lot increments and $10 per leg, no forced upward
    rounding. 65bp each EUR conversion, 2% annual inflation sensitivity,
    no taxes, yield or counterparty failure. Fees and cash draws at start
    of next UTC month plus final stub. No assumption of fresh deposits.
    """
    fx={t:r for t,r,*_ in series("SEURUSDT")}
    fee=.0065
    ticks={"BTCUSDT":.001,"ETHUSDT":.001}
    cash=initial*fx[t0]*(1-fee)
    q={s:0 for s in names}
    def qty(s):
        return q[s]*ticks[s]
    def total(px):
        return fsum(qty(s)*px[s] for s in names)
    def ratio(c,nom):
        return c/nom if nom else float("inf")
    def spotnav():
        return cash+total(spot)
    sched={s:{t-t%(ms//3):(t,r,p) for t,r,p in events[s]} for s in names}
    prev={s:0. for s in names}
    paid=asked=costs=funding=0.
    skipped=rebal=0
    worst=bound=(float("inf"),None)
    peak=last=initial
    peakday=dd=age=0
    pnl=[]
    inactive=0
    active=False
    hit=None
    for d in range(ref.D+1):
        today=ref.ZERO+timedelta(days=d)
        terminal=d==ref.D
        day=t0+d*ms
        if hit:
            # Closed account, EUR cash only and no ongoing platform costs.
            if today.day==1 or terminal:
                asked+=request
                draw=min(request,nav)
                nav-=draw
                paid+=draw
                pnl.append(nav-last+draw)
                last=nav
                inactive+=not active
                active=False
            if nav>=peak: peak,peakday=nav,d
            dd=max(dd,1-nav/peak)
            age=max(age,d-peakday)
            continue
        spot={s:bars["S",s,d][0] for s in names}
        perp={s:bars["P",s,d][0] for s in names}
        for j in range(1 if terminal else 3):
            t=day+j*(ms//3)
            mark={s:marks[s][t][0] for s in names}
            high={s:marks[s][t][1] for s in names}
            cash+=total(prev)-total(mark)
            prev=mark
            def payment(after):
                return fsum(qty(s)*r*(price or mark[s]) for s in names
                    for time,r,price in [sched[s][t]] if (time>t)==after)
            inc=payment(False)
            cash+=inc
            funding+=inc
            margin=ratio(cash,total(mark))
            worst=min(worst,(margin,t)) if total(mark) else worst
            if margin<=.25: raise ValueError(("maintenance",t))
            if j==0:
                due=d>0 and (today.day==1 or terminal)
                draw=0.
                if due:
                    cash-=overhead*fx[t]/(1-fee)
                    asked+=request
                    free=cash-.5*total(mark)
                    draw=0. if terminal else min(request,max(0.,free*(1-fee)/fx[t]))
                    paid+=draw
                    cash-=draw*fx[t]/(1-fee)
                if terminal or (d%7==0 and today.day<=7) or ratio(cash,total(mark))<.40:
                    rebal+=1
                    target={s:0 if terminal else floor(spotnav()/divisor/max(spot[s],perp[s])/ticks[s]) for s in names}
                    for s in names:
                        delta=abs(target[s]-q[s])*ticks[s]
                        if delta and delta*min(spot[s],perp[s])<10:
                            if terminal: raise ValueError("untradeable exit")
                            skipped+=1
                            target[s]=q[s]
                    for _ in range(1000):
                        dq={s:(target[s]-q[s])*ticks[s] for s in names}
                        charges=fsum(abs(dq[s])*(fee*spot[s]+.001*perp[s]) for s in names)
                        left=cash-charges-fsum(dq[s]*(spot[s]+mark[s]-perp[s]) for s in names)
                        req=.5*fsum(target[s]*ticks[s]*mark[s] for s in names)
                        if left>=req: break
                        s=max(names,key=lambda s:target[s]*ticks[s]*mark[s])
                        target[s]-=1
                        if target[s]<0: raise ValueError("insolvent")
                        while target[s] and target[s]!=q[s] and abs(target[s]-q[s])*ticks[s]*min(spot[s],perp[s])<10:
                            target[s]-=1
                    else: raise ValueError("size")
                    if any(0<abs(dq[s])*min(spot[s],perp[s])<10 for s in names):
                        raise ValueError("minimum trade")
                    pre=spotnav()
                    cash=left
                    q=target
                    costs+=charges
                    assert isclose(spotnav(),pre-charges+fsum(dq[s]*(perp[s]-mark[s]) for s in names))
                    assert cash>=.5*total(mark) and total(mark)+total(spot)<=2*spotnav()
                nav=spotnav()*(1-fee)/fx[t]
                if terminal:
                    draw=min(request,nav)
                    paid+=draw
                    nav-=draw
                if due:
                    pnl.append(nav-last+draw)
                    inactive+=not active
                    active=False
                    last=nav
                if nav>=peak:
                    peak,peakday=nav,d
                dd=max(dd,1-nav/peak)
                age=max(age,d-peakday)
            if not terminal:
                active |= any(q.values())
                inc=payment(True)
                cash+=inc
                funding+=inc
                if total(high):
                    reserve=cash+total(mark)
                    bound=min(bound,(reserve/total(high)-1,t))
                    if monitor and reserve/total(high)-1<=.25:
                        rows=read("minute"+str(t))
                        if len(rows)!=480 or any(x[0]!=t+60000*i for i,x in enumerate(rows)):
                            raise ValueError("unmatched minutes")
                        for i,row in enumerate(rows):
                            mark1=dict(zip(names,row[1:3]))
                            level=reserve/total(mark1)-1
                            if level>.25: continue
                            hit=(row[0],level,tuple(map(qty,names)),reserve,mark1)
                            fill=read("exit"+str(t))[i+1]
                            assert fill[0]==row[0]+60000
                            p=total(dict(zip(names,fill[1:3])))
                            sale=total(dict(zip(names,fill[3:5])))
                            charges=p*.001+sale*fee
                            costs+=charges
                            ft,rate=read("fx"+str(t))[i+1]
                            assert ft==fill[0]
                            nav=(reserve-p+sale-charges)*(1-fee)/rate
                            q=dict.fromkeys(names,0)
                            dd=max(dd,1-nav/peak)
                            break
                        if hit: break
    assert len(pnl)==52 and isclose(initial+fsum(pnl)-paid,nav) and not any(q.values())
    return dict(hit=hit,end=nav,real=nav/1.02**(ref.D/365),median=median(pnl),negative=sum(x<0 for x in pnl),
                inactive=inactive,worst_month=min(pnl),requested=asked,paid=paid,shortfall=asked-paid,
                dd_including_draws=dd,longest_underwater_days=age,unrecovered_days=ref.D-peakday,
                min_open=worst,high_bound=bound,skips=skipped,decisions=rebal,fees_usdt=costs,funding_usdt=funding)

if __name__=="__main__":
    bars,marks,events,pool=prepare()
    c2(bars,pool)
    c1(bars,events,marks)
    for divisor,cost,draw,monitor in [(3,0,0,False),(3,0,0,True),(3,5,0,True),(3,5,10,True),
                                      (4,0,0,True),(4,5,0,True),(4,5,10,True)]:
        result=account(bars,marks,events,cost,draw,monitor=monitor,divisor=divisor)
        print(divisor,cost,draw,monitor,result)
        if divisor==3 and cost==0:
            if monitor:
                assert result["hit"][0]==1609717140000 and result["hit"][1]<.25
                assert result["inactive"]==47 and round(result["end"],2)==945.13
            else:
                assert result["min_open"][0]>.25 and result["high_bound"][0]<.25
                assert round(result["end"],2)==1585.78
        if divisor==3 and draw:
            assert round(result["shortfall"],2)==106.87 and result["negative"]==23
        if divisor==4 and not cost:
            assert result["hit"][0]==1609689780000
