"""Conditional envelopes for irregular settlement monitoring. Units: days and mm."""
import numpy as np
from itertools import combinations

def integral(rate,h):
    rate,h=np.broadcast_arrays(rate,h)
    return np.divide(-np.expm1(-rate*h),rate,out=h.astype(float).copy(),where=rate>0)

def fit(a,b,A,B):
    # A/B = exp(rate*a) I(rate,a)/I(rate,b), log form for stability
    target=np.log(A/B)
    left=np.zeros_like(a,dtype=float)
    right=np.maximum(1.,target-np.log(a/b)+1.)/np.minimum(a,b)*2
    for _ in range(55):
        mid=(left+right)/2
        val=mid*a+np.log(integral(mid,a)/integral(mid,b))
        left,right=np.where(val<target,mid,left),np.where(val<target,right,mid)
    return np.where(A*b<=B*a,0.,left)

def envelope(t,y,x,e):
    t,y,x=map(lambda v:np.asarray(v,dtype=float),(t,y,x))
    assert e>=0 and len(t)>=3 and np.all(np.diff(t)>0) and x.min()>t[-1]
    # Conditional lower and upper bounds with prefix contradiction checks.
    i,j,k=np.array(list(combinations(range(len(t)),3))).T
    a,b=t[j]-t[i],t[k]-t[j]
    A,B=y[j]-y[i]+2*e,y[k]-y[j]-2*e
    if np.any(A*b+1e-8<B*a) or np.any(np.maximum.accumulate(y)-y>2*e+1e-8):
        return None
    mask=B>1e-9
    a,b,A,B,k=[z[mask] for z in (a,b,A,B,k)]
    lam=fit(a,b,A,B)
    c=B*np.exp(-lam*b)/integral(lam,b)
    u,v=np.triu_indices(len(t),1)
    slope=(y[v]-y[u]+2*e)/(t[v]-t[u])
    def at(z):
        active=k<np.searchsorted(t,z)
        lower=np.max(y[t<z])-e
        if active.any():
            lower=max(lower,np.max(y[k[active]]-e+c[active]*integral(lam[active],z-t[k[active]])))
        live=t[v]<z
        upper=np.min(y[v[live]]+e+slope[live]*(z-t[v[live]]))
        return lower,upper
    for h in range(2,len(t)):
        low,high=at(t[h])
        if max(low,y[h]-e)>min(high,y[h]+e)+1e-7:
            return None
    lo,hi=np.array([at(z) for z in x]).T
    if np.any(lo>hi+1e-7): return None
    return lo,hi
