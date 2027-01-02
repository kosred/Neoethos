import csv, math, sys
import numpy as np
rows=[r for r in csv.DictReader(open('/home/claude/work/csv/%s.csv'%sys.argv[1])) if int(r['timestamp_ms'])>=1546300800000]
h=np.array([float(r['high']) for r in rows]); l=np.array([float(r['low']) for r in rows]); c=np.array([float(r['close']) for r in rows])
ret=np.diff(np.log(c))
hl=np.log(h/l)**2
base=[]; vol=[]; tail=[]
for i in range(100,len(c)):
    sig=math.sqrt(hl[i-49:i+1].mean()/(4*math.log(2)))
    w=np.sort(ret[i-100:i]); es=np.abs(w[:3]).mean()
    v=c[i]*sig*math.sqrt(5)/1e-4; t=1.25*c[i]*es*math.sqrt(5)/1e-4
    base.append(max(v,t)); vol.append(v); tail.append(t)
base=np.array(base)
bar=(h-l)/1e-4
print(sys.argv[1],'bars',len(c),'median bar range %.1f pips'%np.median(bar),'median base %.0f pips (vol %.0f, tail %.0f)'%(np.median(base),np.median(vol),np.median(tail)))
for m in (0.5,1.0,1.75,3.0): print('  mult %.2f -> median SL %.0f pips'%(m,m*np.median(base)))
