"""Bounded response audit: all times are relative. All scientific execution on hosted runner."""
import os
assert os.environ.get('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from itertools import combinations
def fit(t,y,left,right,w,increment=True,free=True,spectrum=False,cap=None):
    # latent values v_i, kernel coefficients, independent vertical shift and max error
    t,y,left,right,w=map(lambda x:np.asarray(x,float),(t,y,left,right,w))
    assert all(w>=0) and all(right>=left) and all(np.diff(t)>0)
    n=len(y)
    lags=np.unique(np.round(np.r_[(t[:,None]-np.r_[left,right][None,:]).flatten(),(t[:,None]-t[None,:]).flatten()],8))
    lags=lags[lags>0]
    if spectrum:
        lags=np.geomspace(.03,max(t[-1]*100,1),65)
    def basis(x):
        z=np.maximum(0,x)[:,None]
        if spectrum:return w@(-np.expm1(-z/lags))
        return w@np.minimum(z/lags,1.)
    m=len(lags); rows=[];rhs=[]
    I=np.eye(n)
    def add(vec,co,err,upper):
        rows.append(np.r_[vec,co,err]);rhs.append(upper)
    zero=np.zeros(m)
    for i,v in enumerate(y):
        add(I[i],zero,-1,v)
        add(-I[i],zero,-1,-v)
        add(I[i],-basis(t[i]-left),0,0)
        add(-I[i],basis(t[i]-right),0,0)
    if increment:
        for i,j in combinations(range(n),2):
            u=np.clip(t[i],left,right)
            add(I[j]-I[i],basis(t[i]-u)-basis(t[j]-u),0,0)
            v=np.where(t[i]>=right,left,right)
            lo=basis(t[j]-v)-basis(t[i]-v) if not np.any((left<t[i])&(t[i]<right)) else zero
            add(I[i]-I[j],lo,0,0)
    A=np.array(rows);Y=np.array(rhs)
    # Intercept acts on model rows, not on observation rows
    col=-A[:,:n].sum(1)
    col[A[:,-1]<0]=0
    A=np.column_stack([A,col])
    obj=np.zeros(A.shape[1]);obj[-2]=1
    bounds=[(None,None)]*n+[(0,None)]*m+[(0,None),(None,None) if free else (0,0)]
    if cap is not None:
        bounds[n:n+m]=[(0,None) if x==cap else (0,0) for x in lags]
    r=linprog(obj,A_ub=sparse.csr_matrix(A),b_ub=Y,bounds=bounds,method='highs')
    assert r.success,r.message
    return r.fun
def limit(r,e):
    d=1+e
    if r==0:return 2+4*e
    c=d if r>=1 else max(1-e,d/(1+r))
    return d+c+(d-c)/r-1+e
def bench():
    # canonical unit hold, two equal loads, explicit independent LP
    runs=0;err=0
    for r in [0,.01,.025,.05,.1,.25,.5,.75,1,1.5,2,4]:
        T=1+r
        t=np.unique([.5,1,T,T+.5,T+1])
        for e in [0,.01,.025,.05,.1,.2]:
            z=limit(r,e)
            for gain in [z-1e-4,z,z+1e-4]:
                if gain<1:continue
                y=np.minimum(t,1)+gain*np.maximum(0,t-T)
                val=fit(t,y,[0,T],[0,T],[1,1],False,False)
                if gain==z:err=max(err,abs(val-e))
                assert (val<=e+1e-7)==(gain<=z),(r,e,gain,val,z)
                runs+=1
            if e in [.025,.05,.1] and r in [0,.1,.25,.5,1,2]:print('LIMIT',r,e,round(z,6))
    print('THEOREM',runs,err)

def simulate():
    rng=np.random.default_rng(30201)
    for width in [0,.1,.4]:
        for gain in [1.,1.5,2.]:
            z=[]
            for rep in range(90):
                t=np.array([.25,.5,.75,1.,1.3,1.5,1.75,2.,2.25,2.5,3.])
                a=np.array([0.,1.5]);b=a+width
                def g(x):
                    u=np.maximum(0,x)
                    if rep%3==0:return 1-np.exp(-3*u)
                    if rep%3==1:return u/(.2+u)
                    return np.minimum(u,1.)
                loads=rng.uniform(a,b,(4,2))
                y=(g(t[:,None,None]-loads)*[1,gain]).sum(2).mean(1)+rng.uniform(-.02,.02,len(t))
                row=[fit(t,y,c,d,[1,1],inc,False,sp) for c,d,inc,sp in [(b,b,False,False),(a,b,False,False),(a,b,True,False),(a,b,True,True)]]
                assert row[1]<row[2]+1e-6 and row[2]<row[0]+1e-6
                if gain==1:assert row[2]<=.020001
                z.append(row)
            print('SIM',width,gain,(np.array(z)>.020001).sum(0).tolist())

def extra():
    t=np.array([1.,2.,5.25,5.5])
    y=np.array([1.,1.,1.25,2.])
    print('WITNESS',[fit(t,y,[0,3],[0,5],[1,1],inc,False) for inc in (False,True)])
    # New families and seeded intervals, null vs 20%, 50% amplification.
    rng=np.random.default_rng(64003)
    for kind in range(3):
        for gain in [1,1.2,1.5]:
            z=[]
            for _ in range(100):
                a=np.array([0.,1.5]);b=a+.4
                t=np.array([.25,.5,.75,1.,1.3,1.5,1.75,2.,2.25,2.5,3.])+rng.uniform(-.05,.05,11)
                loads=rng.uniform(a,b,(5,2))
                u=np.maximum(0,t[:,None,None]-loads)
                if kind==0:g=1-.6*np.exp(-6*u)-.4*np.exp(-1.5*u)
                elif kind==1:g=np.minimum(u,1)
                else:g=u/(.2+u)
                y=(g*[1,gain]).sum(2).mean(1)+rng.uniform(-.02,.02,len(t))
                ss=np.array([fit(t,y,c,d,[1,1],inc,False,sp) for c,d,inc,sp in [(b,b,False,False),(a,b,False,False),(a,b,True,False),(a,b,True,True)]])
                assert ss[1]<=ss[2]+1e-6 and ss[2]<=ss[0]+1e-6
                if gain==1:assert ss[2]<=.020001
                z.append(ss)
            print('REPLICA',kind,gain,(np.array(z)>.020001).sum(0).tolist())
if __name__=="__main__":
    bench()
    simulate()
    extra()
