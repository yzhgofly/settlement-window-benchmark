from adaptive import *
from finland import section,chart,markers
from test import a,j,series
from external import records

def check(site,items,cut,floor=0,origin=0,mode='MAIN'):
    rows=[]
    for t,y in items:
        n=sum(t<=cut)
        if n<6 or n>=len(t): continue
        t=t-t[0]
        out,need,proxy,e,passed=methods(t[:n],y[:n],t[n:],y[n:],floor,origin)
        rows.append((stats(out,y[n:]),need,proxy,e,passed))
    assert rows
    print(mode,site,cut,'N',len(rows),'need/proxy/e',' '.join('%.2f'%v for v in np.mean([r[1:4] for r in rows],0)),'pass',sum(r[4] for r in rows))
    for key in rows[0][0]:
        v=np.array([r[0][key] for r in rows])
        print('METRIC',site,cut,key,'%.2f %d %d %.2f'%(v[:,0].mean(),v[:,1].sum(),v[:,2].sum(),v[:,3].mean()))
    return rows[0][0]

verify()
for k in [1,2]:
    t,y=section(k)
    site='FI'+str(k)
    base=check(site,[(t,y)],730,5)
    # sensitivity to chart origin and 1 pixel marker location, no tuning
    rng=np.random.default_rng(430+k)
    for shift in ('start','pixel'):
        gains=[]
        for r in range(100 if shift=='pixel' else 1):
            T=t+rng.uniform(-4.2,4.2,len(t)) if shift=='pixel' else t.copy()
            Y=y+rng.uniform(-2,2,len(t)) if shift=='pixel' else y.copy()
            n=sum(T<=730)
            if np.any(np.diff(T)<=0):continue
            rel=T-T[0]
            pred,*_=methods(rel[:n],Y[:n],rel[n:],Y[n:],5,T[0]-21 if shift=='start' else 0)
            stat=stats(pred,Y[n:])
            gains.append(stat['rolling'][0]-stat['autoStop'][0])
        print('ROBUST',site,shift,len(gains),np.round(np.percentile(gains,[0,50,100]),2),sum(v>1e-6 for v in gains))
    # Magenta series only, split hardware generations. Never mix depths.
    im=chart('pwp'+str(k)+'_new')
    x0,x1,y0,y1=[(57,773,56,342),(66,771,67,342)][k-1]
    pts=markers(im,[255,0,255],(x0,x1,y0,y1))
    days=7+(pts[:,0]-x0)*1920/(x1-x0)
    pressure=(y1-pts[:,1])*200/(y1-y0)
    for era,mask in [('early',(days>120)&(days<680)),('late',(days>1150)&(days<t[-1]))]:
        idx=np.flatnonzero(mask)
        if len(idx)<2:print('FAIL insufficient pressure matches',site,era);continue
        i,h=idx[0],idx[-1]
        print('PIEZO',site,era,len(idx),'time range',round(days[i]),round(days[h]),'delta kPa, delta settlement mm',round(pressure[h]-pressure[i],1),round(np.diff(np.interp(days[[i,h]],t,y))[0],1))

for key,data in [('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
 ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
 ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
 ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16)),
 ('Unload',series(j['Figure 5'],[0,3,2],598,2356,7.51))]:
    check(key,[data],120)
check('CA',records,42,3)
pts={r[0]:r[3] for r in j['Figure 6'].iter_rows(min_row=2,values_only=True)
     if r[0] is not None and 1031<=r[0]<=1490 and r[3] is not None}
t,y=np.array(sorted(pts.items())).T
check('Mukasa',[(t-t[0],1000*(y-y[0]))],240)
