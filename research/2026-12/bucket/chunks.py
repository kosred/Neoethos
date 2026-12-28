"""Splits the moments so that one feature build fits: every chunk starts WARM bars before its first moment."""
import numpy as np, os, sys
at=np.load('labels.npz')['at']; os.makedirs('at',exist_ok=True); WARM=10_000; ROWS={'M3':70_000,'M5':70_000,'M15':75_000,'H1':90_000,'H4':90_000,'D1':90_000}; out=[]
for tf in (sys.argv[1:] or ['M3','M5','M15','H1']):
    size=ROWS[tf]
    t=np.loadtxt(f'csv/{tf}.csv',delimiter=',',skiprows=1,usecols=0,dtype=np.int64); step=size if tf=='H1' else size-WARM
    edges=[0]+list(range(WARM+step,len(t),step))+[len(t)]
    if len(edges)>2 and len(t)-edges[-2]<step//3: edges.pop(-2)
    for k,(a,b) in enumerate(zip(edges,edges[1:])):
        lo=t[a] if a else 0; hi=t[b] if b<len(t) else 1735689600000
        q=at[(at>=lo)&(at<hi)]; first=t[max(0,a-WARM)] if a else t[0]
        if len(q)==0: continue
        open(f'at/{tf}_{k}.txt','w').write('\n'.join(map(str,q))+'\n'); out.append(f'{tf} {k} {first} {hi}')
open('chunks.txt','w').write('\n'.join(out)+'\n'); print(len(out)); print('\n'.join(out[:3]+out[-3:]))
