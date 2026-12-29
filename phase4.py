"""Post-pilot comparison. No use of future targets for weights."""
import numpy as np
from adaptive import tolerance,candidate
from test import forecast,a,j,series
from external import records
from finland import section
from identification import detect

def pair(t,y,x):
    p,_=forecast(t,y,x)
    r=np.broadcast_to(p['rolling'],x.shape)
    return r,np.maximum(candidate(t,y,x,0)-r,0.)

def weight(t,y):
    ratios=[]
    for k in range(5,len(t)):
        b,d=pair(t[:k],y[:k],t[k:])
        for r,g,obs in zip(b,d,y[k:]):
            if g>1e-7:ratios.append(((obs-r)/g,g/len(b)))
    if not ratios:return 0.
    half=sum(w for _,w in ratios)/2
    accum=0.
    for ratio,w in sorted(ratios):
        accum+=w
        if accum>=half:return np.clip(ratio,0,1)

def evaluate(t,y,n,floor,truth=None):
    t=t-t[0]
    u,v,x=t[:n],y[:n],t[n:]
    old,d=pair(u,v,x)
    alpha=weight(u,v)
    need,scale=tolerance(u,v)
    e=max(need,scale,floor)
    guarded=np.maximum(old,candidate(u,v,x,e))
    state,_=detect(u,v,max(floor,scale))
    # Only enable corrections on shape-compatible records. Baseline reported separately.
    proposed=old+alpha*d
    screen=proposed if state=='compatible' else old
    actual=y[n:] if truth is None else truth[n:]
    strategies=[old,old+d,old+.5*d,guarded,proposed,screen]
    err=np.abs(np.array(strategies)-actual)
    return np.r_[alpha,int(state=='compatible'),err.mean(axis=1),sum(err[-1]>err[0]+1e-6),sum(err[-1]<err[0]-1e-6)]

def case(name,items,cut,floor=0):
    rows=[]
    for t,y in items:
        n=sum(t<=cut)
        if 6<=n<len(t):rows.append(evaluate(t,y,n,floor))
    print('SITE',name,len(rows),*(round(float(q),3) for q in np.mean(rows,axis=0)))
for i in [1,2]:case('FI'+str(i),[section(i)],730,5)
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

rng=np.random.default_rng(48111)
for group in ['single','slow','log','step','spike','reload']:
    rows=[]
    for _ in range(100):
        t=np.r_[0,np.cumsum(rng.uniform(7,60,14))]
        truth=400*(-np.expm1(-t/rng.uniform(40,500)))
        if group=='slow':truth+=600*(-np.expm1(-t/1500))
        if group=='log':truth+=60*np.log1p(t/30)
        if group=='reload':truth[7:]+=100*(-np.expm1(-(t[7:]-t[6])/100))
        y=truth+rng.uniform(-5,5,len(t))
        if group=='step':y[7:]+=40
        if group=='spike':y[7]+=40
        rows.append(evaluate(t,y,9,5,truth))
    print('STRESS',group,len(rows),*(round(float(q),3) for q in np.mean(rows,axis=0)))
