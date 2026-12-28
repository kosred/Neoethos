"""PR 62, issuecomment-8135395119. Descriptive 19703 gross paths. No trading.
python paths.py test           # synthetic parity and controls only
python paths.py hist dir       # new output dir, ONLY the preverified bounded.npy
Requires NumPy, pandas, local tzdata and sibling hist85.py. No network.
"""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from hist85 import settle

DIGEST = "790e2d591dae6166873abfe260e691d2c44d0cc34ed4f789219f4cccabc51e80"
DATES = pd.bdate_range("2012-01-02", "2019-12-31", tz="Europe/London")
MID = DATES.as_unit('s').asi8 // 60
SLOTS = np.arange(435, 961, 15)
START = MID[:, None] + SLOTS
H = ['15', '30', '60', '120', '240', '20h']
N = 418 * 5


def digest(a):
    return hashlib.sha256(a.astype('<i8', copy=False).tobytes()).hexdigest()


def fixture():
    # Reconstruct the shared rough(41) recipe from c17e7b63 independently.
    gen = np.random.default_rng(41)
    minutes = np.arange(np.datetime64('2011-12-26','m').astype(int),
                        np.datetime64('2019-12-31T20:59').astype(int))
    minutes = minutes[(minutes//1440 + 3) % 7 < 5]
    n = minutes.size
    valid = gen.uniform(size=n) > .002
    for start in gen.integers(n, size=300):
        valid[start:start+gen.integers(5,900)] = False
    for day in gen.integers(n//1440, size=20):
        valid[day*1440:(day+1)*1440] = False
    vol = gen.choice([0,2,6,15], n//30+1, p=[.05,.35,.4,.2])
    steps = np.rint(gen.standard_normal(4*n).reshape(n,4)
                    * np.repeat(vol,30)[:n,None]).astype('i8')
    steps[gen.integers(n,size=400),0] += gen.integers(-150,150,size=400)
    ticks = 80000 + abs((45000 + steps.cumsum()) % 120000 - 60000)
    p = ticks.reshape(n,4)
    return np.c_[minutes,p[:,0],p.max(1),p.min(1),p[:,3]][valid]


def choose(side):
    # First per day per side, regardless of subsequent outcome availability.
    out = np.zeros_like(side)
    for s in (-1, 1):
        m = side == s
        out[m & (m.cumsum(1) == 1)] = s
    return out


def grid(rows):
    minute = rows[:,0]
    def at(t, col):
        i = minute.searchsorted(t).clip(max=len(rows)-1)
        return np.where(minute[i] == t, rows[i,col], 0)
    # Strict 30 minutes covers both SMAs. 0 indicates an absent positive price.
    c = at(START[:,:,None] - np.arange(2,32),4)
    last = c[:,:,0]
    a,b = [np.sign(c[:,:,:w].sum(2)-w*last) for w in (5,30)]
    dip = np.where(c.all(2) & (a == b), a, 0)
    night = MID[:,None] + np.arange(420)
    high,low = at(night,2),at(night,3)
    known = (high > 0).sum(1)[:,None] >= 378
    top = high.max(1)[:,None]
    bottom = np.where(low == 0, np.iinfo('i8').max, low).min(1)[:,None]
    def breach(h,l):
        return np.where(last > h,1,np.where(last < l,-1,0))
    def prev(x):
        return np.roll(x,1,axis=0)
    outside = breach(top,bottom)
    common = known & prev(known)
    common[0] = False
    today = np.where(known & (dip == outside),dip,0)
    inside = np.where(known & (outside == 0),dip,0)
    prior = np.where(common & (dip == breach(prev(top),prev(bottom))),dip,0)
    same = np.where(common,today,0)
    groups = dict(rule=today, inside=inside, comparable=same, prior=prior,
                  shared=np.where(same == prior,same,0),
                  today_only=np.where(prior == 0,same,0),
                  prior_only=np.where(same == 0,prior,0))
    ends = np.concatenate([START[:,:,None] + np.array([14,29,59,119,239]),
                           np.broadcast_to(MID[:,None]+1199, START.shape)[:,:,None]],2)
    op = at(START,1)[:,:,None]
    cl = at(ends,4)
    path = np.where((op>0) & (cl>0), (cl-op)/10., np.nan)
    holes = ends-START[:,:,None]+1 - (minute.searchsorted(ends+1)
                                      - minute.searchsorted(START)[:,:,None])
    return groups,path,holes


def indices(side):
    d,j = np.nonzero(side)
    return np.c_[d,j,side[d,j]]


def stats(idx,path,shift=0):
    d,j,side = idx.T
    donor = (d - 5*shift) % N
    valid = donor < len(path)
    x = path[donor[valid],j[valid]] * side[valid,None]
    ok = np.isfinite(x).all(1)
    x = x[ok]
    n = len(x)
    mean = x.mean(0) if n else np.full(6,np.nan)
    residual = np.zeros((N,6))
    np.add.at(residual,d[valid][ok],x-mean)
    se = np.sqrt((residual**2).sum(0))/max(1,n)
    z = np.divide(mean,se,out=np.full(6,np.nan),where=se>0)
    return n,mean,se,z


def null(idx,path):
    z = stats(idx,path)[3]
    draws = np.array([stats(idx,path,k)[3] for k in range(8,411)])
    if not np.isfinite(draws).all() or not np.isfinite(z).all():
        raise ValueError("Undefined statistic")
    ranks = 1 + (draws.max(1)[:,None] >= z).sum(0)
    return ranks/404,draws

def labels(rows, active):
    # Existing 8/5 convention, independent of fixed-horizon availability.
    y = np.full(START.shape,9)
    gap,tie = np.zeros((2,*START.shape),bool)
    for d,j in zip(*np.nonzero(active)):
        t = int(START[d,j])
        i = rows[:,0].searchsorted(t)
        if i == len(rows) or rows[i,0] != t:
            continue
        chunk = rows[i:i+60].tolist()
        u,v = [settle(chunk,t,60,s,chunk[0][1]) for s in (1,-1)]
        if u[0] is None or v[0] is None:
            continue
        assert not (u[1] == v[1] == 'win')
        y[d,j] = int(u[1]=='win')-int(v[1]=='win')
        gap[d,j] = u[3] or v[3]
        tie[d,j] = u[2] or v[2]
    return y,gap,tie


def output(rows, dest):
    groups,path,holes = grid(rows)
    y,gap,tie = labels(rows,np.any(list(groups.values()),axis=0))
    idx = indices(choose(groups['rule']))
    p,draws = null(idx,path)
    print("first",len(idx),digest(idx),stats(idx,path),"adjusted p",p)
    print("max z quantile",np.quantile(draws.max(1),.975))
    with (dest/'paths.csv').open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['set','part','h','chosen','used','mean_pips','day_se','z',
                         'p_max6_primary','own_n','own_mean','with_holes','with','against',
                         'neither','unresolved','gap85','tie85','unique_days',
                         'plus_n','plus_mean','minus_n','minus_mean']+
                        [str(yr)+suffix for yr in range(2012,2020) for suffix in ('_n','_mean')])
        def val(x):
            return round(float(x),9) if np.isfinite(x) else ''
        for key,side in groups.items():
            variants = dict(first=choose(side),all=side)
            for k,clock in enumerate(('0715','0730','0745','0800')):
                variants[clock] = np.where(np.arange(36)%4==k,side,0)
            for part,s in variants.items():
                ix = indices(s)
                n,m,e,z = stats(ix,path)
                d,j,sign = ix.T
                raw = path[d,j]*sign[:,None]
                use = np.isfinite(raw).all(1)
                assert n == use.sum()
                signed = y[d,j]*sign
                counts = [int((signed==v).sum()) for v in (1,-1,0)]
                counts += [len(ix)-sum(counts),gap[d,j].sum(),tie[d,j].sum(),len(np.unique(d[use]))]
                slices = [sign==1,sign==-1]+[DATES.year.to_numpy()[d]==yr for yr in range(2012,2020)]
                for h,name in enumerate(H):
                    avail = np.isfinite(raw[:,h])
                    more = []
                    for mask in slices:
                        a = raw[mask & use,h]
                        more.extend([len(a),val(a.mean()) if len(a) else ''])
                    primary = key=='rule' and part=='first'
                    writer.writerow([key,part,name,len(ix),n,val(m[h]),val(e[h]),val(z[h]),
                                     val(p[h]) if primary else '',avail.sum(),
                                     val(raw[avail,h].mean()) if avail.any() else '',
                                     (holes[d[use],j[use],h]>0).sum(),*counts,*more])
    np.savetxt(dest/'null.csv',np.c_[np.arange(8,411),draws],delimiter=',',
               fmt=['%d']+['%.12f']*6,header='week,'+','.join(H),comments='')


def tests():
    a = fixture()
    assert digest(a)=='6a5a4a922a4ba6cffedc81be7fed1d2401bb871f148064bb5892a14a02316d09'
    groups,path,holes = grid(a)
    pick = choose(groups['rule'])
    ix = indices(pick)
    assert len(ix)==1193 and digest(ix)=='f5e43e9567ad8fe51d5497188f26d9adac2d3a21f6704b22d52edc45d6c81078'
    n,m,e,z = stats(ix,path)
    assert n == 1131 and (np.count_nonzero(pick,axis=1)==2).any()
    np.testing.assert_allclose(m,[-.099204,-.043767,-.549514,-.623873,-1.162334,-1.725464],atol=5e-7,rtol=0)
    np.testing.assert_allclose(z,[-.611086,-.178126,-1.593426,-1.304379,-1.662689,-1.724274],atol=5e-7,rtol=0)
    assert (groups['today_only']+groups['shared']==groups['comparable']).all()
    assert (groups['prior_only']+groups['shared']==groups['prior']).all()
    # Direct UTC and day-crossover checks for both GMT and BST.
    for d in range(len(MID)):
        day = DATES[d].date()
        assert START[d,0] == int(pd.Timestamp(str(day)+' 07:15',tz='Europe/London').timestamp()/60)
        assert START[d,-1]+239 == int(pd.Timestamp(str(day)+' 19:59',tz='Europe/London').timestamp()/60)
    # Removing a first endpoint must not allow replacing that start.
    d,j,s = next((d,j,s) for d,j,s in ix if np.isfinite(path[d,j]).all()
                 and (groups['rule'][d,j+1:]==s).any())
    lost = a[a[:,0]!=MID[d]+1199]
    g2,p2,_ = grid(lost)
    assert np.array_equal(g2['rule'],groups['rule']) and np.isnan(p2[d,j,-1])
    assert np.isfinite(p2[d,j,:4]).all() and stats(ix,p2)[0] < n
    # Mirror all OHLC and check controls and endpoint signs.
    turned = a.copy()
    turned[:,1:] = 300000-a[:,[1,3,2,4]]
    g3,p3,h3 = grid(turned)
    assert all(np.array_equal(g3[k],-v) for k,v in groups.items())
    assert np.array_equal(p3,-path,equal_nan=True) and np.array_equal(h3,holes)
    # Cross-check padded week mapping, means and cluster denominator independently.
    pad = np.pad(path,((0,N-len(path)),(0,0),(0,0)),constant_values=np.nan)
    for k in (0,8,207,410):
        rolled = np.roll(pad,5*k,axis=0)[:len(path)]
        keep = (pick!=0) & np.isfinite(rolled).all(2)
        daily = (np.nan_to_num(rolled)*(pick*keep)[:,:,None]).sum(1)
        mu = daily.sum(0)/keep.sum()
        se = np.linalg.norm(daily-keep.sum(1)[:,None]*mu,axis=0)/keep.sum()
        q,mm,ee,_ = stats(ix,path,k)
        assert q == keep.sum()
        np.testing.assert_allclose([mm,ee],[mu,se],atol=1e-12)
    return a


if __name__ == '__main__':
    if sys.argv[1:] == ['test']:
        import tempfile
        with tempfile.TemporaryDirectory() as work:
            output(tests(),Path(work))
            t = pd.read_csv(Path(work)/'paths.csv')
            assert len(t)==252 and t.p_max6_primary.count()==6
            assert (t['with']+t.against+t.neither+t.unresolved==t.chosen).all()
            print(t.iloc[:6,:19].to_string(index=False))
    elif len(sys.argv)==3 and sys.argv[1]=='hist':
        dest = Path(sys.argv[2])
        dest.mkdir(exist_ok=False)
        # Only the previously isolated 2012-19 bid array, never a broader export.
        rows = np.load('bounded.npy',allow_pickle=False)
        if rows.shape!=(2970850,5) or rows.dtype!=np.dtype('<i8') or digest(rows)!=DIGEST:
            raise ValueError('unexpected input')
        output(rows,dest)
    else:
        raise SystemExit(__doc__)

