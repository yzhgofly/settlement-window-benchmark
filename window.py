"""Critical tolerances via elimination. Only aggregate diagnostics are reported."""
import numpy as np
from scipy.optimize import linprog
from identification import contrasts,detect
def windows(t,y):
    C=contrasts(t)
    obs=C@y
    z=max(0.,obs.max())/2
    levels=[]
    for k in range(1,len(t)):
        d=C[:,k:].sum(1)
        p=d>1e-12
        m=d< -1e-12
        val=max(0.,np.max(obs[~(p|m)],initial=0.))
        if np.any(m):
            for q in np.flatnonzero(p):
                val=max(val,np.max((d[q]*obs[m]-d[m]*obs[q])/(d[q]-d[m])))
        levels.append(val/2)
    low,second=sorted(levels)[:2]
    upper=min(z,second)
    return z,low,upper,levels

def verify():
    rng=np.random.default_rng(707)
    worst=0
    for _ in range(100):
        n=9
        t=np.r_[0.,np.cumsum(rng.uniform(1,100,n-1))]
        y=np.cumsum(rng.uniform(-50,100,n))
        z,l,u,levels=windows(t,y)
        D=np.diff(np.eye(n),axis=0)/np.diff(t)[:,None]
        for j,r in enumerate(levels,1):
            S=np.column_stack((np.eye(n),np.arange(n)>=j))
            A=np.vstack([S,-S,np.column_stack((np.vstack([-D,np.diff(D,axis=0)]),np.zeros(2*n-3)))])
            A=np.c_[A,np.r_[-np.ones(2*n),np.zeros(2*n-3)]]
            res=linprog(np.r_[np.zeros(n+1),1],A_ub=A,b_ub=np.r_[y,-y,np.zeros(2*n-3)],bounds=[(None,None)]*(n+1)+[(0,None)])
            assert res.success
            worst=max(worst,abs(res.fun-r))
        if u-l>1e-6:assert detect(t,y,(u+l)/2)[0]=='unique'
        assert detect(t,y,z+1e-5)[0]=='compatible'
    print('VERIFY5',800,worst)
    assert worst<1e-6

if __name__=='__main__':
    verify()
    from test import a,j,series
    from finland import section
    from external import records
    pts={r[0]:r[3] for r in j['Figure 6'].iter_rows(min_row=2,values_only=True) if r[0] is not None and 1031<=r[0]<=1490 and r[3] is not None}
    t,y=np.array(sorted(pts.items())).T
    for name,data in [('FI1',section(1)),('FI2',section(2)),('Mukasa',(t,1000*(y-y[0]))),
      ('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
      ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
      ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
      ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16)),
      ('Unload',series(j['Figure 5'],[0,3,2],598,2356,7.51))]:
        z,l,u,levels=windows(*data)
        print('ZONE',name,*(round(v,6) for v in (z,l,u,u-l)),int(np.argmin(levels))+2 if u-l>1e-7 else 0)
    w=[windows(t,y) for t,y in records if len(t)>=5]
    print('CAZONE',len(w),sum(u-l>1e-7 for z,l,u,_ in w))
