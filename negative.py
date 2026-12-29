from adaptive import methods,stats
from finland import section
import numpy as np
rng=np.random.default_rng(571)
for site in (1,2):
    t,_=section(site)
    t=t-t[0]
    n=9
    for kind in ('exact','noise','drift','step'):
        rows=[]
        for tau in (120,360,720,1440):
            true=500*(1-np.exp(-t/tau))
            for _ in range(1 if kind=='exact' else 25):
                y=true.copy()
                if kind!='exact':y+=rng.uniform(-5,5,len(y))
                if kind=='drift':y+=t/100
                if kind=='step':y[7:]+=20
                out,*_=methods(t[:n],y[:n],t[n:],y[n:],5)
                scores=stats(out,true[n:])
                rows.append([scores[k][0] for k in ('rolling','recent','auto','autoStop','marginStop')]+[scores['autoStop'][2]])
        arr=np.array(rows)
        print('TRIAL',site,kind,len(rows),'MAE',np.round(arr[:,:5].mean(0),2),'worse_paths',int(sum(arr[:,3]>arr[:,0]+1e-6)),'worse_pts',int(sum(arr[:,5])))
