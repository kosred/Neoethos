# Where the front contract of the future changes and by how much, against the CFD on the same index.
# both.pkl: common minutes of both, column b = basis in basis points. Neither price series may be published here.
import pandas as pd, numpy as np
j=pd.read_pickle('both.pkl'); e=j.index.tz_localize('UTC').tz_convert('America/New_York'); j=j.assign(e=e,s=(e+pd.Timedelta(hours=6)).date)
out=[]
for y in range(2015,2025):
    for m in (3,6,9,12):
        f=pd.Timestamp(y,m,1); third=f+pd.Timedelta(days=(4-f.dayofweek)%7+14)
        w=j[(j.s>=(third-pd.Timedelta(days=9)).date())&(j.s<=(third+pd.Timedelta(days=3)).date())]
        b=w.groupby('s').b.median(); d=b.diff()
        # step at the best single minute: compare the medians 120 minutes on each side
        x=w.b.to_numpy(); k=120; roll=pd.Series(x).rolling(k).median().to_numpy()
        step=np.full(len(x),0.); step[k:len(x)-k]=roll[2*k-1:len(x)-1][:len(x)-2*k]-roll[k-1:len(x)-k-1][:len(x)-2*k]
        i=np.abs(step).argmax(); out.append((third.date(),w.e.iloc[i].strftime('%a %Y-%m-%d %H:%M'),round(step[i],1),str(d.abs().idxmax()),round(d[d.abs().idxmax()],1)))
r=pd.DataFrame(out,columns=['third_friday','switch_ny','step_bp','session','session_step_bp']); print(r.to_string())
r.to_csv('switch.csv',index=False)
c=j[(j.e.dt.hour*60+j.e.dt.minute).between(570,959)]; g=c.groupby('s').b.agg(['median','std']); print('basis noise inside cash hours, bp: median sd',g['std'].median().round(2),'days over 10',(g['std']>10).sum(), g[g['std']>10].index.tolist()[:12])
