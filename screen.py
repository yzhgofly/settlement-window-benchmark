"""Exploratory screen. A witnessed fit can veto adjustment. No witness does not exclude a fit."""
import numpy as np
from adaptive import methods,stats
from test import a,j,series
from finland import section
from external import records

def witness(t,y,e):
    # Including infinite time constant (linear limiting curve) and very rapid decay.
    d=t[-1]
    lam=np.r_[0.,np.geomspace(1e-4/d,1e2/min(np.diff(t)),2001)]
    i,k=np.triu_indices(len(t),1)
    A=np.exp(-lam[:,None]*t[i])*(-np.expm1(-lam[:,None]*(t[k]-t[i])))
    A[0]=t[k]-t[i]
    diff=y[k]-y[i]
    left=diff-2*e
    right=diff+2*e
    if np.any(right < -1e-8):return False
    low=np.max(np.divide(left,A,out=np.zeros_like(A),where=A>1e-14),axis=1)
    high=np.min(np.divide(right,A,out=np.full_like(A,np.inf),where=A>1e-14),axis=1)
    # Verify actual offset feasibility (including saturated amplitudes).
    valid=np.where(np.maximum(low,0)<=high+1e-9)[0]
    if not len(valid):return False
    G=-np.expm1(-lam[:,None]*t)
    G[0]=t
    residual=y-np.maximum(low[valid],0)[:,None]*G[valid]
    return bool(np.min(np.ptp(residual,axis=1))<=2*e+1e-7)

def policy(t,y,n,floor,truth=None):
    t=t-t[0]
    u,v=t[:n],y[:n]
    pred,_,_,e,_=methods(u,v,t[n:],y[n:],floor)
    veto=witness(u,v,e)
    base=np.broadcast_to(pred['rolling'],y[n:].shape)
    # Apply either full or attenuated uplift, stopping after first observed overshoot.
    full=pred['noMargin']
    stop=np.r_[True,~np.maximum.accumulate(((full>base)&(full>y[n:]+e))[:-1])]
    actual=y[n:] if truth is None else truth[n:]
    p=[base,pred['autoStop'],base if veto else pred['autoStop'],base if veto else np.where(stop,full,base)]
    errs=np.abs(np.array(p)-actual)
    return np.r_[int(veto),errs.mean(1),np.sum(errs[2:]>errs[0]+1e-6,axis=1)]

def case(name,data,cut,floor=0):
    rows=[]
    for t,y in data:
        n=sum(t<=cut)
        if 6<=n<len(t):rows.append(policy(t,y,n,floor))
    print('SCREEN',name,len(rows),np.round(np.mean(rows,axis=0),3))
for idx in (1,2):case('Fin'+str(idx),[section(idx)],730,5)
for key,data in [('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
 ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
 ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
 ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16)),
 ('Unload',series(j['Figure 5'],[0,3,2],598,2356,7.51))]:
    case(key,[data],120)
case('CA',records,42,3)
pts={r[0]:r[3] for r in j['Figure 6'].iter_rows(min_row=2,values_only=True)
     if r[0] is not None and 1031<=r[0]<=1490 and r[3] is not None}
t,y=np.array(sorted(pts.items())).T
case('Mukasa',[(t-t[0],1000*(y-y[0]))],240)

rng=np.random.default_rng(571)
for site in (1,2):
    t,_=section(site)
    t=t-t[0]
    for kind in ('exact','noise','drift','step','unseen'):
        if kind=='unseen':
            previous=rng
            rng=np.random.default_rng(20100+site)
        rows=[]
        for tau in (120,360,720,1440):
            true=500*(1-np.exp(-t/tau))
            for _ in range(1 if kind=='exact' else 25):
                y=true.copy()
                if kind=='unseen':
                    T=10**rng.uniform(2,3.6)
                    true=500*(1-np.exp(-t/T))
                    y=true.copy()
                if kind!='exact':y+=rng.uniform(-5,5,len(y))
                if kind=='drift':y+=t/100
                if kind=='step':y[7:]+=20
                rows.append(policy(t,y,9,5,true))
        print('CONTROL',site,kind,len(rows),np.round(np.mean(rows,axis=0),3))
        if kind=='unseen':rng=previous
