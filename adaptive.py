import numpy as np
from itertools import combinations
from scipy.optimize import linprog
from bounds import envelope
from test import forecast

def tolerance(t,y):
    i,j,k=np.array(list(combinations(range(len(t)),3))).T
    chord=y[i]+(y[k]-y[i])*(t[j]-t[i])/(t[k]-t[i])
    need=max(np.max(np.maximum.accumulate(y)-y),np.max(chord-y[j]))/2
    w=np.diff(t)[:-1]/(t[2:]-t[:-2])
    err=y[1:-1]-(1-w)*y[:-2]-w*y[2:]
    proxy=np.median(abs(err)/np.sqrt(1+w*w+(1-w)**2))/.67448975
    return need,proxy

def verify():
    rng=np.random.default_rng(1024)
    worst=0
    for n in (4,8,16,32):
        for _ in range(125):
            t=np.cumsum(rng.uniform(.1,20,n))
            y=np.cumsum(rng.normal(1,5,n))
            E=np.eye(n)
            R=np.diff(E,axis=0)/np.diff(t)[:,None]
            mat=np.vstack([E,-E,-R,np.diff(R,axis=0)])
            right=np.r_[y,-y,np.zeros(2*n-3)]
            A=np.column_stack((mat,np.r_[-np.ones(2*n),np.zeros(2*n-3)]))
            ref=linprog(np.r_[np.zeros(n),1],A_ub=A,b_ub=right,bounds=[(None,None)]*n+[(0,None)])
            assert ref.success
            worst=max(worst,abs(ref.fun-tolerance(t,y)[0]))
    print('PROOF 500 LP max discrepancy',worst)
    assert worst<1e-6

def candidate(t,y,x,e,origin=0):
    # use measured anchors only, each later than halfway through observed time
    u=t[-1]
    use=(t>=u/2)&(t<u)
    if not use.any(): return np.full(len(x),y[-1])
    slopes=np.maximum(0,y[-1]-y[use]-2*e)/np.log((u+origin)/(t[use]+origin))
    return y[-1]-2*e+np.median(slopes)*np.log((x+origin)/(u+origin))

def methods(t,y,x,truth,floor=0,origin=0):
    p,_=forecast(t,y,x)
    base=p['rolling']
    need,scale=tolerance(t,y)
    e=max(need,scale,floor)
    cand=candidate(t,y,x,e,origin)
    raw=candidate(t,y,x,0,origin)
    band=envelope(t,y,x,e)
    out={m:p[m] for m in ['rolling','log','median','Asaoka','hyperbola'] if m in p}
    out['recent']=raw
    out['auto']=np.maximum(base,cand)
    out['noMargin']=np.maximum(base,raw)
    for tag,m in [('half',.5),('double',2)]:
        out[tag]=np.maximum(base,candidate(t,y,x,m*e,origin))
    # stop after an overprediction exceeding the margin on a modified point
    fail=(cand>base)&(cand>truth+e)
    enabled=np.r_[True,~np.maximum.accumulate(fail)[:-1]]
    out['autoStop']=np.where(enabled,out['auto'],base)
    if band is not None:
        lo,hi=band
        bad=(truth<lo-e-1e-7)|(truth>hi+e+1e-7)
        active=np.r_[True,~np.maximum.accumulate(bad)[:-1]]
        for tag,l in [('direct',lo),('margin',lo-e)]:
            out[tag]=np.maximum(base,l)
            out[tag+'Stop']=np.where(active,out[tag],base)
    return out,need,scale,e,band is not None

def stats(out,truth):
    ref=abs(out['rolling']-truth)
    row={}
    for name in ['rolling','log','median','recent','auto','noMargin','half','double','autoStop','direct','margin','directStop','marginStop']:
        val=np.broadcast_to(out.get(name,out['rolling']),truth.shape)
        err=abs(val-truth)
        row[name]=(err.mean(),sum(err<ref-1e-6),sum(err>ref+1e-6),val[-1]-truth[-1])
    return row
