import json,sys,glob,collections
for d in sys.argv[1:]:
    f=glob.glob(d+'/*genes.json')
    if not f: continue
    g=json.load(open(f[0])); r=g['replaced']; n=len(g['effective_features']); c=g['candidates']
    act=lambda x:{a for a,w in zip(x['names'],x['weights']) if abs(w)>1e-6}
    A=[act(x) for x in c]; terms=sum(map(len,A))/len(A)
    print('==',d,'replaced',r,'exposed',r in g['effective_features'] if r else None,'cands',len(c),'chance %.2f%%'%(100*terms/n))
    for key in ('fitness','sharpe_ratio','generation'):
        o=sorted(range(len(c)),key=lambda i:-c[i][key])
        print('  by',key,*['top %d: %.2f%%'%(k,100*sum(r in A[i] for i in o[:k])/k) for k in (50,200,1000,3000,len(c))])
    cnt=collections.Counter(a for s in A for a in s)
    print('  rank of planted among columns by use',1+[a for a,_ in cnt.most_common()].index(r) if r in cnt else None,'of',len(cnt), cnt.most_common(4))
