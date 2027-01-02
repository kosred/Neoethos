import json,sys,glob,os,re
for d in sys.argv[1:]:
    log=open(os.path.join(d,'run.log')).read()
    out=re.findall(r'^outcome=.*$|^portfolio=.*$|^candidates_using.*$|^exit=.*$',log,re.M)
    pbo=re.findall(r'PBO [0-9.]+ exceeds[^\n\]]{0,40}',log)
    print('==',d,' | '.join(out), pbo[:1])
    f=glob.glob(os.path.join(d,'*-funnel.json'))
    if f:
        c=json.load(open(f[0])).get('candidate_census',{})
        print('  funnel',{k:c.get(k) for k in ('ga_returned_candidates','quality_evaluated','walkforward_tested','walkforward_passed','portfolio_selected')})
    g=glob.glob(os.path.join(d,'*-genes.json'))
    genes={}
    if g:
        j=json.load(open(g[0]))
    o=glob.glob(os.path.join(d,'*-oos.json'))
    if o:
        for s in json.load(open(o[0]))['strategies']:
            t=s['forward_test']
            print('  holdout %s trades=%d PF=%.2f net=%.1f DD=%.2f win=%.2f'%(s['exact_gene_hash'][-6:],t['trade_count'],t['profit_factor'],t['net_profit'],t['max_drawdown'],t['win_rate']))
