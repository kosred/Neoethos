"""Independent implementation of eecdefdb PREREG_crypto.md for PR #62.
No file reads, downloads, exchange access, leverage recommendations or tuning.

Call run(bars, paid, ends) with independently validated pre-cutoff mappings.
Day 0 = Mon 2020-09-07 UTC, D = 2024-12-30 open, 225 full weeks.
bars[(leg, symbol, day)] = (open, close, quote volume), leg P/S, e.g.
BTCUSDT. Supply daily history from -130 or earlier including dead names.
paid[(symbol, d)] = list of (UTC seconds since day 0, rate, mark price)
for (d-1,d]. Use [] only for verified empty intervals. Missing is unknown.
ends[(leg,symbol)] = last trading day (confirmed delisting, never infer
from end of file). Inputs must have audited coverage and correct timestamps.

Choices where text is ambiguous: 130 consecutive completed days at monthly
refresh, rank perps before spot matching, lagged spot availability, simple
returns, sample sigma annualized sqrt(365), signal window [T-7d,T) and
payment window (T-7d,T]. C2 retain first, then highest eligible.
Current UTC opens for trades, equal dollar legs, fixed quantities between
rebalances, daily open 2x cap after fees, no intraday margin simulation.
Terminal liquidation, daily NAV drawdown, weekly simple returns, uncorrected
Bartlett HAC. Rerun stress from scratch. Output is conditional research.
"""
from datetime import date, timedelta
from math import fsum, isfinite, sqrt
from statistics import stdev

ZERO = date(2020, 9, 7)
D = (date(2024, 12, 30) - ZERO).days
B = (date(2022, 11, 1) - ZERO).days
DAY = 86400
EXCLUDE = {"USDC", "BUSD", "DEFI", "BTCDOM", "FOOTBALL", "BLUEBIRD"}
RULES = ("T1", "T2", "C1", "C2", "X1", "X2")


def hac(r):
    n = len(r)
    if n < 5:
        raise ValueError("short HAC")
    mu = fsum(r)/n
    x = [v-mu for v in r]
    q = fsum(v*v for v in x)
    for lag in range(1, 5):
        q += 2*(1-lag/5)*fsum(a*b for a,b in zip(x, x[lag:]))
    return mu*n/sqrt(q) if q > 0 and min(r) != max(r) else None


def universe(bars, names, d):
    ranks = []
    for s in names:
        if not s.endswith("USDT") or s[:-4] in EXCLUDE:
            continue
        if all(("P", s, i) in bars for i in range(d-130, d)):
            ranks.append((-fsum(bars["P",s,i][2] for i in range(d-30,d)), s))
    return [s for _,s in sorted(ranks)[:30]]


def funding(paid, s, d):
    # A payment at d belongs to the old position, not the new signal.
    return fsum(rate for j in range(d-7,d+1)
                for sec, rate, _ in paid[s,j] if (d-7)*DAY <= sec < d*DAY)*365/7


def weights(rule, bars, paid, pool, held, d):
    def close(s, lag):
        return bars["P",s,d-lag][1]

    def ret(s, days):
        return close(s,1)/close(s,days+1)-1

    if rule in ("T1","T2"):
        w = {}
        for s in pool[:10]:
            r = [ret(s, h) for h in (20,60,120)]
            trend = sum((x>0)-(x<0) for x in r)/3
            sigma = stdev(close(s,k)/close(s,k+1)-1 for k in range(1,61))*sqrt(365)
            if sigma > 0 and (trend > 0 or rule == "T2"):
                w["P",s] = trend*.2/(sigma*10)
        return w
    if rule in ("C1","C2"):
        pairs = ["BTCUSDT", "ETHUSDT"]
        size = 1/3
        if rule == "C2":
            size = 1/15
            rates = {s:funding(paid,s,d) for s in pool if ("S",s,d-1) in bars}
            order = sorted(rates, key=lambda s:(-rates[s],s))
            pairs = [s for s in order if ("S",s) in held and rates[s] >= .05]
            pairs += [s for s in order if ("S",s) not in held and rates[s] > .15]
        return {(leg,s):sign*size for s in pairs[:10] for leg,sign in (("S",1),("P",-1))}
    if rule not in ("X1","X2"):
        raise ValueError(rule)
    scores = {s:funding(paid,s,d) if rule=="X1" else -ret(s,28) for s in pool}
    order = sorted(scores, key=lambda s:(scores[s],s))
    k = len(order)//5
    if not k:
        return {}
    return {("P",s):sign*.5/k for sign,group in ((1,order[:k]),(-1,order[-k:])) for s in group}


def replay(rule, bars, paid, ends, names, stress):
    fees = {"P":.002, "S":.0095} if stress else {"P":.001, "S":.0065}
    nav, positions, pool = 1., {}, []
    ledger = []
    for d in range(D+1):
        # Mark old units to today's open and book (yesterday,today] first.
        def price(key):
            return bars[key+(d,)][0]

        before = nav
        income = turnover = expense = move = 0.
        for key,q in positions.items():
            move += q*(price(key)-bars[key+(d-1,)][0])
            if key[0]=="P":
                income -= q*fsum(rate*mark for _,rate,mark in paid[key[1],d])
        nav += move + income
        at_open = nav
        if nav <= 0:
            raise ValueError((rule,d,"insolvent before trading"))
        monthly = d%7==0 and (ZERO+timedelta(days=d)).day<=7
        if monthly and d<D and rule!="C1":
            pool = universe(bars,names,d)
        if d==D:
            target = {}
        elif monthly or (d%7==0 and rule!="C1"):
            eligible = [s for s in pool if ends.get(("P",s),D)>=d]
            w = weights(rule,bars,paid,eligible,positions,d)
            target = {key:v*nav/price(key) for key,v in w.items() if v}
        else:
            target = positions.copy()
        keys = sorted(set(target)|set(positions))

        def cost(f):
            return fsum(fees[k[0]]*price(k)*abs(target.get(k,0)*f-positions.get(k,0))
                        for k in keys)

        gross = fsum(abs(q)*price(k) for k,q in target.items())
        scale = 1.
        if gross > 2*(nav-cost(1.)):
            if nav <= cost(0.):
                raise ValueError("insolvent at liquidation")
            lo,hi = 0.,1.
            for _ in range(60):
                mid = (lo+hi)/2
                if mid*gross <= 2*(nav-cost(mid)):
                    lo = mid
                else:
                    hi = mid
            scale = lo
        expense = cost(scale)
        turnover = fsum(price(k)*abs(target.get(k,0)*scale-positions.get(k,0)) for k in keys)
        nav -= expense
        positions = {k:q*scale for k,q in target.items()}
        exposure = gross*scale/nav
        # A confirmed delisting closes both hedge legs. Charge the extra
        # penalty only on the discontinued instrument. No next-day lookup.
        dead = {k[1] for k in positions if ends.get(k)==d}
        for key in list(positions):
            if key[1] not in dead:
                continue
            q = positions.pop(key)
            last = bars[key+(d,)][1]
            # Delisting close treated as end of its trading day. Require
            # explicit final funding coverage. Nothing held past the close.
            if key[0]=="P":
                carry = -q*fsum(rate*mark for _,rate,mark in paid[key[1],d+1])
                income += carry
                nav += carry
            pnl = q*(last-price(key))
            fee = abs(q)*last*(fees[key[0]]+.01*(ends.get(key)==d))
            move += pnl
            turnover += abs(q)*last
            expense += fee
            nav += pnl-fee
        if nav<=0 or not isfinite(nav):
            raise ValueError((rule,d,"invalid equity"))
        ledger.append((nav,move,income,expense,turnover,exposure,at_open))
        if abs(nav-before-move-income+expense)>1e-10*max(1.,before):
            raise ArithmeticError("ledger imbalance")
    return ledger


def metrics(log):
    wealth = [row[0] for row in log]
    peak, dd = 1.,0.
    for value in wealth:
        peak = max(peak,value)
        dd = max(dd,1-value/peak)
    # Monday transaction costs at the start of each holding week.
    # Initial wealth is one. Intermediate boundary excludes that day's
    # trades, terminal liquidation belongs to the last week.
    def pre(d):
        return log[d][6]
    checkpoints = [1.] + [pre(d) for d in range(7,D,7)] + [wealth[-1]]
    weeks = [v/u-1 for u,v in zip(checkpoints,checkpoints[1:])]
    return dict(A=pre(B)-1, B=wealth[-1]/pre(B)-1, total=wealth[-1]-1,
                t=hac(weeks), dd=dd, weeks=len(weeks))


def run(bars, paid, ends):
    names = sorted({s for leg,s,d in bars if leg=="P"})
    for (leg,s,d),(op,cl,vol) in bars.items():
        if d>D+1 or leg not in ("P","S") or not (op>0 and cl>0 and vol>=0 and isfinite(op+cl+vol)):
            raise ValueError(("bad bar",leg,s,d))
    for (s,d),events in paid.items():
        if d>D+1 or len({e[0] for e in events})!=len(events):
            raise ValueError(("funding coverage",s,d))
        if any(not ((d-1)*DAY<t<=d*DAY and mark>0 and isfinite(rate) and isfinite(mark))
               for t,rate,mark in events):
            raise ValueError(("funding inputs",s,d))
    out = {}
    for rule in RULES:
        base,stress = [metrics(replay(rule,bars,paid,ends,names,flag)) for flag in (False,True)]
        passed = (base["A"]>0 and base["B"]>0 and base["t"] is not None
                  and base["t"]>=2.4 and base["dd"]<=.30 and stress["total"]>0)
        out[rule] = base,stress,passed
    return out


def checks():
    assert D==225*7 and ZERO+timedelta(days=B)==date(2022,11,1)
    assert hac([.01]*225) is None
    symbols = ["BTCUSDT","ETHUSDT"]+[f"Q{i:02}USDT" for i in range(28)]
    bars,paid = {},{}
    for k,s in enumerate(symbols):
        for d in range(-130,D+1):
            p = 100 + (k-14)*d/1000 + (d%3)*.02
            bars["P",s,d] = p,p,100+k
            bars["S",s,d] = p,p,100+k
            paid[s,d] = [(d*DAY,(k-14)*.00005,p)]
    pool = universe(bars,symbols,0)
    assert pool == symbols[::-1]
    assert len(universe(bars,symbols,-1)) == 0
    assert len(weights("T1",bars,paid,pool,{},0)) == 10
    assert min(weights("T2",bars,paid,pool[::-1],{},0).values()) < 0
    for rule in ("X1","X2"):
        w = weights(rule,bars,paid,pool,{},0)
        assert len(w)==12 and abs(fsum(w.values()))<1e-10
        assert w["P",symbols[0]]*(1 if rule=="X1" else -1)>0
    s = symbols[14]
    paid[s,0] = [(0,.003,100)]
    assert funding(paid,s,0)==0
    assert ("S",s) not in weights("C2",bars,paid,[s],{},0)
    assert .003*365/7 > .15
    assert ("S",s) in weights("C2",bars,paid,[s],{},7)
    assert funding(paid,s,8)==0
    print("C2 strict prior vs inclusive annualized",0,.003*365/7)
    # Test the original six rules at both costs over every synthetic day.
    result = run(bars,paid,{})
    assert len(result)==6
    trend = replay("T1",bars,paid,{},symbols,False)
    assert 1.999999 < max(row[5] for row in trend) <= 2+1e-10
    for rule,(base,stress,passed) in result.items():
        for m in (base,stress):
            assert m["weeks"]==225
            assert abs((1+m["A"])*(1+m["B"])-1-m["total"]) < 1e-10
        print(rule,"synthetic",round(base["total"],6),round(stress["total"],6),passed)
    # Flat matched legs. The payment at entry is not earned. The one at
    # the next Monday is paid on prior quantity and the actual mark.
    for s in symbols[:2]:
        for d in range(D+1):
            bars["S",s,d] = bars["P",s,d] = (100.,100.,1.)
            paid[s,d] = []
    paid["BTCUSDT",0] = [(0,.1,100)]
    paid["BTCUSDT",7] = [(7*DAY,.003,110)]
    log = replay("C1",bars,paid,{},symbols,False)
    assert abs(log[0][0]-.995)<1e-12
    assert abs(log[7][2]-.0011)<1e-12
    assert log[7][4]==0 and log[-1][5]==0
    assert max(row[5] for row in log)<=2+1e-10
    # Remove a cross-sectional instrument after its confirmed last day.
    dead = symbols[-1]
    last = 2
    for i in range(last+1,D+1):
        del bars["P",dead,i]
    tail = replay("X1",bars,paid,{("P",dead):last},symbols,False)
    assert tail[last][3]>0 and tail[last+1][3]==0
    paid[dead,1] = [(0,.003,100)]
    try:
        run(bars,paid,{("P",dead):last})
    except ValueError as exc:
        assert "funding inputs" in str(exc)
    else:
        raise AssertionError("misbucketed event")
    print("synthetic checks passed")


def calibration():
    """Only the t component. No performance claim or change to the gate.
    Optional NumPy 2.2.4 and SciPy 1.15.3. Stationary zero-mean Gaussian
    AR(1) paths with paired innovations. Bartlett via moving sums with
    zero padding, checked against the direct lag-product implementation.
    """
    import numpy as np
    from scipy.signal import lfilter
    for rho in (0., .3):
        gen = np.random.default_rng(62)
        reject = 0
        for _ in range(100):
            z = gen.standard_normal((1000,225))
            z[:,0] /= np.sqrt(1-rho*rho)
            a = lfilter([1],[1,-rho],z,axis=1)
            err = a-a.mean(axis=1,keepdims=True)
            e = np.pad(err,((0,0),(5,5))).cumsum(axis=1)
            vv = ((e[:,5:]-e[:,:-5])**2).sum(axis=1)/5
            t = a.sum(axis=1)/np.sqrt(vv)
            assert abs(hac(a[0].tolist())-t[0]) < 1e-10
            reject += int((t>=2.4).sum())
        print("rho, single rejections/100000, implied union if independent",
              rho, reject, 1-(1-reject/100000)**6)


if __name__=="__main__":
    import sys
    checks()
    if sys.argv[1:] == ["--calibrate"]:
        calibration()
