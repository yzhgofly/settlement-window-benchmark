"""Independent controls, no field input."""
import numpy as np
from scipy.optimize import linprog
from itertools import combinations

def contrasts(t):
    n=len(t)
    eye=np.eye(n)
    i,j=np.triu_indices(n,1)
    D=eye[i]-eye[j]
    i,j,k=np.array(list(combinations(range(n),3))).T
    w=((t[j]-t[i])/(t[k]-t[i]))[:,None]
    return np.vstack([D,(1-w)*eye[i]+w*eye[k]-eye[j]])

def detect(t,y,e):
    C=contrasts(t)
    obs=C@y-2*e
    if obs.max()<=1e-8:return 'compatible',{}
    allowed={}
    for j in range(1,len(t)):
        d=C[:,j:].sum(1)
        p=d>1e-12
        m=d< -1e-12
        if np.any(obs[~(p|m)]>1e-8):continue
        L=np.max(obs[p]/d[p],initial=-np.inf)
        H=np.min(obs[m]/d[m],initial=np.inf)
        if L<=H+1e-8:allowed[j]=(L,H)
    return {0:'outside',1:'unique'}.get(len(allowed),'multiple'),allowed

def reference(t,y,e,j):
    n=len(t)
    S=np.column_stack((np.eye(n),np.arange(n)>=j))
    D=np.diff(np.eye(n),axis=0)/np.diff(t)[:,None]
    A=np.vstack([S,-S,np.column_stack((np.vstack([-D,np.diff(D,axis=0)]),np.zeros(2*n-3)))])
    b=np.r_[y+e,e-y,np.zeros(2*n-3)]
    ans=[]
    for sign in [1,-1]:
        res=linprog(np.r_[np.zeros(n),sign],A_ub=A,b_ub=b,bounds=(None,None))
        if res.status==2:return None
        assert res.success or res.status==3
        ans.append(sign*res.fun if res.success else -sign*np.inf)
    return ans

def distance(X,z):
    M=np.vstack([X,-X])
    r=linprog(np.r_[np.zeros(X.shape[1]),1],A_ub=np.column_stack([M,-np.ones(len(M))]),b_ub=np.r_[z,-z],bounds=(None,None))
    assert r.success
    return r.fun,r.x[:-1]

if __name__=='__main__':
    rng=np.random.default_rng(47091)
    counts=0
    for i in range(100):
        t=np.r_[0,np.cumsum(rng.uniform(2,90,8))]
        y=250*(-np.expm1(-t/150))+rng.uniform(-5,5,9)
        y[rng.integers(1,9):]+=rng.choice([-40,40])
        state,allowed=detect(t,y,5)
        for j in range(1,9):
            ref=reference(t,y,5,j)
            if state=='compatible':assert ref is not None and ref[0]<=1e-7 and ref[1]>=-1e-7
            else:
                assert (ref is None)==(j not in allowed)
                if ref is not None:assert np.allclose(allowed[j],ref,atol=1e-6)
            counts+=1
    print('VERIFY locations',counts)
    for kind in ('clean','plus10','plus20','plus40','minus20','minus40','drift','reload','spike'):
        table=dict(compatible=0,unique=0,multiple=0,outside=0)
        right=0
        for rep in range(500):
            t=np.r_[0,np.cumsum(rng.uniform(5,60,11))]
            y=400*(-np.expm1(-t/rng.uniform(40,500)))+rng.uniform(-5,5,len(t))
            j=rng.integers(2,11)
            if kind=='reload':y[j:]+=40*(-np.expm1(-(t[j:]-t[j-1])/20))
            if kind=='drift':y+=.1*t
            if kind=='spike':y[j]+=40
            if kind.startswith(('plus','minus')):
                delta=int(kind[-2:])*(-1 if kind.startswith('minus') else 1)
                y[j:]+=delta
            state,allowed=detect(t,y,5)
            table[state]+=1
            if kind.startswith(('plus','minus')) and state!='compatible':
                assert j in allowed and allowed[j][0]-1e-7<=delta<=allowed[j][1]+1e-7
                right+=int(state=='unique' and j in allowed)
        print('JUMP',kind,*table.values(),right)
    for T in (90,365,1095,2190):
        t=np.linspace(0,T,13)
        z=np.log1p(t/30)
        f=-np.expm1(-t/180)
        for name,X in [('known',np.c_[np.ones(len(t)),f]),('drift',np.c_[np.ones(len(t)),f,t/T]),
                       ('multi',np.c_[np.ones(len(t)),f,t/T,-np.expm1(-t/60),-np.expm1(-t/720)])]:
            rho,w=distance(X,z)
            width=10/rho
            assert np.isclose(np.max(abs(width*(z-X@w))),10)
            print('WIDTH',T,name,round(rho,6),round(width,2))
