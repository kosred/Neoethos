import json, struct, glob, math, sys, datetime as dt
from statistics import NormalDist
N01=NormalDist(); G=0.5772156649015329
def decode(p):
    b=open(p,'rb').read(); periods=struct.unpack_from('<I',b,16)[0]
    keys=struct.unpack_from('<%dq'%periods,b,40); c=40+8*periods; rows=[]
    while c+2<=len(b):
        n=struct.unpack_from('<H',b,c)[0]; sid=b[c+2:c+2+n].decode(); c2=c+2+n+8
        if c2+8*periods>len(b): break
        rows.append((sid,struct.unpack_from('<%dd'%periods,b,c2))); c=c2+8*periods
    return keys,rows
def sharpe(x):
    n=len(x); m=sum(x)/n; v=sum((a-m)**2 for a in x)/(n-1)
    if v<=0: return None
    return m/math.sqrt(v)
def moments(x):
    n=len(x); m=sum(x)/n; s=math.sqrt(sum((a-m)**2 for a in x)/n)
    return (sum(((a-m)/s)**3 for a in x)/n, sum(((a-m)/s)**4 for a in x)/n)
def dsr(x, sr_star):
    sr=sharpe(x)
    if sr is None: return 0.0
    sk,ku=moments(x); den=1-sk*sr+(ku-1)/4*sr*sr
    return N01.cdf((sr-sr_star)*math.sqrt(len(x)-1)/math.sqrt(max(den,1e-12)))
def sr_star(var,n):
    return math.sqrt(var)*((1-G)*N01.inv_cdf(1-1/n)+G*N01.inv_cdf(1-1/(n*math.e)))
def month_key(y,m): return y*12+m
STAGE1_END=month_key(2020,4)  # first month the GA never saw
for name in sys.argv[1:]:
    f=glob.glob(f'/home/claude/work/control/{name}/ledger/**/trial_returns.v1.bin',recursive=True)[0]
    keys,rows=decode(f)
    pref=name.split('_')[0]; genes=json.load(open(glob.glob(f'/home/claude/work/control/{name}/*-genes.json')[0]))
    port=[g['strategy_id'] for g in genes['portfolio']]
    print(f'== {name}: {len(rows)} trials, {len(keys)} months, portfolio {len(port)}')
    for label,idx in (('all months',[i for i,k in enumerate(keys)]),('unseen by GA',[i for i,k in enumerate(keys) if k>=STAGE1_END])):
        rs=[(sid,[r[i] for i in idx]) for sid,r in rows]
        srs=[(sharpe(x),sid,x) for sid,x in rs]; srs=[t for t in srs if t[0] is not None]
        vals=[t[0] for t in srs]; mu=sum(vals)/len(vals); var=sum((v-mu)**2 for v in vals)/(len(vals)-1)
        champ=max(srs)
        for nlabel,n in (('N=screened',len(rows)),('N=200k',200000)):
            s=sr_star(var,n)
            pd=[dsr(x,s) for sid,x in rs if sid in port]
            print(f'  {label:13s} {nlabel:10s} months={len(idx)} luck_bar={s:.3f} champion_sr={champ[0]:.3f} champion_DSR={dsr(champ[2],s):.3f} portfolio_DSR={["%.2f"%v for v in pd]}')
