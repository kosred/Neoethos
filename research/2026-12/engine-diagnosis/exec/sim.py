import numpy as np, csv
rows=[r for r in csv.reader(open('/home/claude/work/csv/H1.csv'))][1:]
rows=[r for r in rows if int(r[0])>=1546300800000]
o,h,l,c=(np.array([float(r[k]) for r in rows]) for k in (1,2,3,4))
n=len(c); pip=1e-4; H=24
prev=np.r_[o[0],c[:-1]]
tr=np.maximum(h-l,np.maximum(abs(h-prev),abs(l-prev)))
atr=np.array([tr[max(0,i-13):i+1].mean() for i in range(n)])
z=np.full(n,np.nan)
for i in range(14,n-H): z[i]=(c[i+H]-c[i])/(atr[i]*H**0.5)
z=(z-np.nanmean(z))/np.nanstd(z)
cost=0.8+0.2+6/9.2            # pips per round trip: spread + slippage + commission

def run(sig, sl, tp, fill='next_close', max_hold=0, reverse=False):
    pos=0; res=[]; bars=[]; train=int(n*0.8)
    for i in range(1,train):
        if pos:
            x=None
            if pos==1:
                if l[i]<=entry-sl*pip: x=entry-sl*pip
                elif h[i]>=entry+tp*pip: x=entry+tp*pip
            else:
                if h[i]>=entry+sl*pip: x=entry+sl*pip
                elif l[i]<=entry-tp*pip: x=entry-tp*pip
            if x is None and max_hold and i-ei>=max_hold: x=c[i]
            if x is None and reverse and sig[i-1]==-pos: x=c[i]
            if x is not None:
                res.append(pos*(x-entry)/pip-cost); bars.append(i-ei); pos=0
            continue
        s=sig[i-1]
        if s:
            pos=s; ei=i
            entry=c[i] if fill=='next_close' else o[i]
            if fill=='next_open':          # entry bar itself can hit a barrier
                if pos==1 and l[i]<=entry-sl*pip: res.append(-sl-cost); bars.append(0); pos=0
                elif pos==-1 and h[i]>=entry+sl*pip: res.append(-sl-cost); bars.append(0); pos=0
                elif pos==1 and h[i]>=entry+tp*pip: res.append(tp-cost); bars.append(0); pos=0
                elif pos==-1 and l[i]<=entry-tp*pip: res.append(tp-cost); bars.append(0); pos=0
    r=np.array(res)
    wr=(r>0).mean(); pf=r[r>0].sum()/max(1e-9,-r[r<0].sum())
    return f"trades={len(r):5d} win={wr*100:5.1f}% PF={pf:5.2f} net_pips={r.sum():9.0f} per_trade={r.mean():6.1f} hold_bars={np.median(bars):5.0f}"

for thr in (0.5,1.0):
    sig=np.where(z>thr,1,np.where(z<-thr,-1,0))
    print(f"--- oracle threshold {thr}: bars with a signal {np.mean(sig!=0)*100:.0f}%")
    for sl,tp in ((30,60),(50,190)):
        for name,kw in (('engine (SL/TP only)',{}),('+ time exit 24h',{'max_hold':24}),('+ exit on opposite',{'reverse':True}),
                        ('+ both',{'max_hold':24,'reverse':True}),('both + entry at next open',{'max_hold':24,'reverse':True,'fill':'next_open'})):
            print(f"SL{sl:3d} TP{tp:3d} {name:28s}", run(sig,sl,tp,**kw))
