import os
assert os.environ.get('GITHUB_ACTIONS')=='true'
# Unequal stages. The exact analytical threshold is independently checked
# by maximizing the final amplification in a point-value LP (not hinge weights).
import numpy as np
from scipy.optimize import linprog
def threshold(r,b,e):
    d=1+e
    if r==0:return (d*(2+b)-1+e)/b
    c=max(1-e,d/(1+r)) if r*b<1 else d
    return (d+b*c+(d-c)/r-1+e)/b
def direct(r,b,e):
    T=1+r
    t=np.unique([.5,1,T,T+.5,T+1])
    times=np.unique(np.r_[0,t,.5,1.])
    eye=np.eye(len(times)+1)
    G=lambda x:eye[np.argmin(abs(times-x))]
    slope=np.diff(eye[:-1],axis=0)/np.diff(times)[:,None]
    rows=[*np.diff(slope,axis=0),-slope[-1]]
    rhs=[0]*len(rows)
    for ti in t:
        row=G(ti)
        if ti>T:row=row+b*G(ti-T)-b*(ti-T)*eye[-1]
        rows.extend([row,-row])
        rhs.extend([min(ti,1)+e,-min(ti,1)+e])
    res=linprog(-eye[-1],A_ub=rows,b_ub=rhs,bounds=[(0,0)]+[(0,None)]*(len(times)-1)+[(1,None)])
    assert res.success
    return -res.fun
rng=np.random.default_rng(65255)
vec=[(r,b,e) for b in [.25,.5,1,2,4] for r in [0,.05,.25,.5,1,2,4,1/b] for e in [0,.01,.05,.1]]
vec+=[(10**rng.uniform(-2,1),10**rng.uniform(-1,1),rng.uniform(0,.3)) for i in range(500)]
diff=[abs(threshold(r,b,e)-direct(r,b,e)) for r,b,e in vec]
print('SHARP',len(diff),max(diff))
assert max(diff)<1e-6
for b in [.5,1,2]:
    print('DESIGN',b,[round(threshold(r,b,.05),4) for r in [0,.1,.25,.5,1,2,3]])


# Summary of paired sections, not individual measurements. IJGCH 7(1) paper 3 Fig 2.
from stage import fit
t=np.array([0,20,40,60,80,100,120,130,140,160,180,200,220])
y=np.array([0,65,155,215,320,435,730,980,1065,1135,1200,1245,1300])
for width in [20,40,60,120]:
    b=np.arange(width,121,width)
    w=np.array([.20,.12,.08,.18,.10,.32]).reshape(len(b),-1).sum(1)
    for free in [False,True]:
        print('CASE JP',width,free,[round(fit(t,y,l,h,w,inc,free),5) for l,h,inc in [(b,b,False),(b-width,b,False),(b-width,b,True)]])
print('CASE hold only',fit(t[6:]-120,y[6:],[0],[0],[1],True,True))
