exec(open('dsr.py').read().split("for name in sys.argv[1:]:")[0])
def rel(r):
    eq=1.0; out=[]
    for v in r:
        if eq<=0: out.append(0.0); continue
        out.append(max(v/eq,-1.0)); eq+=v
    return out
for name in sys.argv[1:]:
    f=glob.glob(f'/home/claude/work/control/{name}/ledger/**/trial_returns.v1.bin',recursive=True)[0]
    keys,rows=decode(f)
    genes=json.load(open(glob.glob(f'/home/claude/work/control/{name}/*-genes.json')[0]))
    port=[g['strategy_id'] for g in genes['portfolio']]
    print(f'== {name}: {len(rows)} trials, {len(keys)} months, exported portfolio {len(port)}')
    allm=list(range(len(keys))); uns=[i for i,k in enumerate(keys) if k>=STAGE1_END]
    for label,idx,conv in (('all raw',allm,False),('all equity',allm,True),('unseen raw',uns,False),('unseen equity',uns,True)):
        rs=[]
        for sid,r in rows:
            r=rel(r) if conv else r
            rs.append((sid,[r[i] for i in idx]))
        srs=[(sharpe(x),sid,x) for sid,x in rs]; srs=[t for t in srs if t[0] is not None]
        vals=[t[0] for t in srs]; mu=sum(vals)/len(vals); var=sum((v-mu)**2 for v in vals)/(len(vals)-1)
        s=sr_star(var,len(rows))
        passed=[(sid,x) for sr,sid,x in srs if sr>s and dsr(x,s)>=0.95]
        pd=[dsr(x,s) for sid,x in rs if sid in port]
        print(f'  {label:13s} luck_bar={s:.3f} trials_passing={len(passed)} best_sr={max(vals):.3f} portfolio_DSR={["%.2f"%v for v in pd]}')
