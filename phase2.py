import numpy as np
from bounds import envelope
from test import a,j,series,forecast

# Numerical checks of the conditional claim; no field record used.
rng=np.random.default_rng(271828)
for trial in range(500):
    t=np.r_[0,np.cumsum(rng.uniform(.5,50,9))]
    x=t[-1]+np.array([1,30,365,1500])
    m=1 if trial%4==0 else 4
    tau=10**rng.uniform(1.8,3.5,(m,1))
    amplitude=rng.uniform(10,1500,(m,1))
    slope=0 if m==1 else rng.uniform(0,.5)
    def truth(u): return (amplitude*(-np.expm1(-u/tau))).sum(axis=0)+slope*u
    e=[0,1,5,25][trial%4]
    y=truth(t)+rng.uniform(-e,e,len(t))
    band=envelope(t,y,x,e)
    assert band is not None,trial
    l,r=band
    assert np.all(l<=truth(x)+1e-6) and np.all(r>=truth(x)-1e-6),trial
    if m==1: assert np.allclose(l,truth(x),atol=1e-6)
print('SYNTHETIC 500 passed')
# Decreasing rate alone is insufficient. Constant then declining to zero.
l,_=envelope([0,1,2],[0,1,2],[3],0)
assert l[0]>2.5
print('COUNTEREXAMPLE linear tail rate falls from 1 to 0, lower',l[0],'truth 2.5')

def evaluate(site,data,ages):
    t,y=data
    for age in ages:
        n=sum(t<=age)
        assert n>=6 and n<len(t)
        x=t[n:]
        pred,best=forecast(t[:n],y[:n],x)
        print('CASE',site,age,n,len(x),best,'last_age',t[n-1])
        for e in (0,1,5,10,25,50,100):
            result=envelope(t[:n],y[:n],x,e)
            if result is None:
                print('REJECT',site,age,e)
                continue
            lo,hi=result
            for key in ['rolling','log','median','hyperbola','Asaoka']:
                if key not in pred: continue
                old=pred[key]
                new=np.maximum(lo,old)
                actual=y[n:]
                err0,err1=abs(old-actual),abs(new-actual)
                print('RESULT',site,age,e,key,len(x),int(sum(new>old+1e-6)),int(sum(err1>err0+1e-6)),
                      int(sum(lo>actual+e+1e-6)),int(sum(hi<actual-e-1e-6)),
                      '%.2f %.2f %.2f %.2f %.2f'%(err0.mean(),err1.mean(),old[-1]-actual[-1],new[-1]-actual[-1],np.mean(hi-lo)))

for site,data in [
  ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
  ('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
  ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
  ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16)),
  ('Unload',series(j['Figure 5'],[0,3,2],598,2356,7.51))]:
    evaluate(site,data,[120,150])

pts={r[0]:r[3] for r in j['Figure 6'].iter_rows(min_row=2,values_only=True)
     if r[0] is not None and 1031<=r[0]<=1490 and r[3] is not None}
t,y=np.array(sorted(pts.items())).T
assert t[0]==1031 and t[-1]==1490
evaluate('Mukasa',(t-t[0],1000*(y-y[0])),[180,240,300])
