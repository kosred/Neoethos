import numpy as np, sys
for tf in ["M15","H1","H4"]:
    a=np.load(f"/home/claude/work/{tf}.npy"); n=a.shape[1]
    with open(f"/home/claude/work/{tf}.bin","wb") as f:
        np.int64(n).tofile(f); a[2].tofile(f); a[3].tofile(f); a[4].tofile(f)
    h,l,c=a[2],a[3],a[4]
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    k=2/15; e=np.empty(n); e[0]=tr[0]
    for i in range(1,n): e[i]=e[i-1]+k*(tr[i]-e[i-1])
    print(tf,"bars",n,"median EMA-ATR14 pips = %.2f"%(np.median(e[14:])/1e-4), " first 200k: %.2f"%(np.median(e[14:200000])/1e-4))
