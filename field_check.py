"""Fixed full windows, descriptive only. Never print individual input values."""
import numpy as np
from identification import detect,contrasts
from test import a,j,series
from external import records
from finland import section

def check(name,items):
    items=[(t,y) for t,y in items if len(t)>=5]
    for e in (2,3,5,10,20):
        counts=dict(compatible=0,unique=0,multiple=0,outside=0)
        ref=[]
        for t,y in items:
            assert np.all(np.diff(t)>0)
            state,_=detect(t,y,e)
            counts[state]+=1
            ref.append(max(0,np.max(contrasts(t)@y))/2)
        print('FIELD5',name,e,len(items),sum(len(t) for t,y in items),*counts.values(),round(np.median(ref),3))
    for e in (5,10):
        for offset in (-40,40):
            counts=[0]*5
            for t,y in items:
                if detect(t,y,e)[0]!='compatible':continue
                for idx in range(2,len(t)-1):
                    z=y.copy()
                    z[idx:]+=offset
                    state,opts=detect(t,z,e)
                    counts[0]+=1
                    counts[dict(compatible=1,unique=2,multiple=3,outside=4)[state]]+=1
                    if state!='compatible': assert idx in opts and opts[idx][0]-1e-6<=offset<=opts[idx][1]+1e-6
            print('INJECT',name,e,offset,*counts)
for i in (1,2):check('FI'+str(i),[section(i)])
for key,data in [('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
 ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
 ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
 ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16)),
 ('Unload',series(j['Figure 5'],[0,3,2],598,2356,7.51))]:
    check(key,[data])
check('CA',records)
pts={r[0]:r[3] for r in j['Figure 6'].iter_rows(min_row=2,values_only=True)
     if r[0] is not None and 1031<=r[0]<=1490 and r[3] is not None}
t,y=np.array(sorted(pts.items())).T
check('Mukasa',[(t,1000*(y-y[0]))])
