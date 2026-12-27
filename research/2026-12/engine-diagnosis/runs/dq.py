import csv,sys,datetime as dt,collections
rows=list(csv.DictReader(open(sys.argv[1])))
bad=collections.Counter(); ex=[]
prev=None
for r in rows:
    t=int(r['timestamp_ms']); y=dt.datetime.fromtimestamp(t/1000,dt.timezone.utc).year
    o,h,l,c=(float(r[k]) for k in ('open','high','low','close'))
    flags=[]
    if min(o,h,l,c)<=0: flags.append('nonpositive')
    if h<l or h<max(o,c)-1e-9 or l>min(o,c)+1e-9: flags.append('ohlc_inconsistent')
    if min(o,h,l,c)>0 and (h-l)>0.03: flags.append('range>300pips')
    if prev and prev>0 and c>0 and abs(c/prev-1)>0.02: flags.append('jump>2%')
    for f in flags:
        bad[(y,f)]+=1
        if y>=2019 and len(ex)<8: ex.append((dt.datetime.fromtimestamp(t/1000,dt.timezone.utc).isoformat()[:16],f,o,h,l,c))
    prev=c
for k in sorted(bad): print(k,bad[k])
print(len(rows),'rows'); print(*ex,sep='\n')
