import numpy as np
from identification import detect,distance

state,c=detect(np.arange(4.),np.array([0.,1.,12.,13.]),0)
assert state=='multiple' and c[1][0]<=-10<=c[1][1] and c[2][0]<=10<=c[2][1]
print('AUDIT ambiguity verified')
# Nested monitoring versus fixed observation count. Drift plus 3 exponentials.
for grid in ['fixed13','nested']:
    for end in (90,360,1080,2160):
        t=np.linspace(0,end,13) if grid=='fixed13' else np.arange(0,end+1,15.)
        z=np.log1p(t/30)
        X=np.c_[np.ones(len(t)),t/end,-np.expm1(-t/60),-np.expm1(-t/180),-np.expm1(-t/720)]
        rho,_=distance(X,z)
        h=(t>=60).astype(float)
        r2,_=distance(np.c_[X,h],z)
        print('GRID',grid,end,len(t),round(10/rho,3),round(10/r2,3))
# Mismatched errors. Reference observes the same instrument offset on a stable target.
# Log only vetoes a located event, never imputes an offset. Unlogged reloading included.
rng=np.random.default_rng(24717)
for kind in ('clean','common40','local40','reload','spike','drift','double'):
    stats={e:np.zeros(7,int) for e in (2,5,10)}
    for _ in range(500):
        t=np.r_[0,np.cumsum(rng.uniform(5,60,11))]
        y=400*(-np.expm1(-t/rng.uniform(40,500)))+rng.uniform(-5,5,len(t))
        ref=rng.uniform(-5,5,len(t))
        k=rng.integers(2,11)
        if kind in ('local40','common40'):y[k:]+=40
        if kind=='common40':ref[k:]+=40
        if kind=='reload':y[k:]+=40*(-np.expm1(-(t[k:]-t[k-1])/20))
        if kind=='spike':y[k]+=40
        if kind=='drift':y+=.1*t
        if kind=='double':y[3:]+=40;y[8:]-=30
        logged=kind=='reload' and rng.random()<.8
        for e,s in stats.items():
            flag,intervals=detect(t,y,e)
            s[0]+=flag=='compatible'
            s[1]+=flag=='unique'
            s[2]+=flag=='multiple'
            s[3]+=flag=='outside'
            if flag!='unique':continue
            idx,(lo,hi)=next(iter(intervals.items()))
            s[4]+=not(logged and abs(idx-k)<=1)
            # Independent repeated reference differences; intersect all bounds.
            dif=ref[idx:,None]-ref[None,:idx]
            confirmed=(max(lo,dif.max()-2*e)<=min(hi,dif.min()+2*e)+1e-8 and
                       np.ptp(ref[:idx])<=2*e and np.ptp(ref[idx:])<=2*e and np.ptp(ref)>2*e)
            s[5]+=confirmed
            s[6]+=confirmed and idx==k
    for e,s in stats.items():print('CHECK4',kind,e,*s)
