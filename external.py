from datetime import date
import xlrd
import numpy as np
from headers import sheets
from test import forecast,a,j,series
from bounds import envelope
sheet=next(s for s in sheets if s.name=='Figure 8')
days=[xlrd.xldate_as_datetime(x,0).date() for x in sheet.row_values(0)[2:]]
assert days==sorted(set(days)) and days[0].year==2010
print('CALENDAR',days[0],days[-1],len(days))
records=[]
for r in range(1,sheet.nrows):
    vals=[((d-date(2010,6,18)).days,-304.8*v) for d,v in zip(days,sheet.row_values(r)[2:])
          if isinstance(v,float) and date(2010,6,18)<=d<=date(2010,8,26)]
    if vals:
        t,y=np.array(vals).T
        records.append((t,y-y[0]))
def score(records,cut,e):
    output=[]
    for t,y in records:
        n=sum(t<=cut)
        if n<6 or n==len(y): continue
        t=t-t[0]  # original calendar cut retained; anchor at first actual reading
        x=t[n:]
        pred,_=forecast(t[:n],y[:n],x)
        old=pred['rolling']
        truth=y[n:]
        band=envelope(t[:n],y[:n],x,e)
        lo,hi=band if band is not None else (old,old)
        # A broken bound at time i disables all subsequent adjustments.
        failed=(truth<lo-e-1e-7)|(truth>hi+e+1e-7)
        active=np.r_[True,np.logical_not(np.maximum.accumulate(failed)[:-1])]
        for method,new in [('direct',np.maximum(old,lo)),('guard',np.where(active,np.maximum(old,lo-e),old))]:
            gain=abs(truth-old)-abs(truth-new)
            output.append((method,band is not None,len(x),sum(new>old+1e-6),sum(gain< -1e-6),sum(gain>1e-6),
                abs(truth-old).mean(),abs(truth-new).mean(),int(band is not None and failed.any()),int(gain.mean() < -1e-6)))
    for method in ('direct','guard'):
        arr=np.array([z[1:] for z in output if z[0]==method],float)
        if not len(arr): print('EMPTY',cut); continue
        print('FIELD',cut,e,method,len(arr),*arr[:,:5].sum(0).astype(int),'%.2f %.2f'%tuple(arr[:,5:7].mean(0)),*arr[:,7:].sum(0).astype(int))
print('California',len(records))
for cut in [35,42,49]:
    for e in [3,5,10]: score(records,cut,e)
print('Prior records, exploratory')
for key,data in [('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
 ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
 ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
 ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16))]:
    print('PRIOR',key)
    for e in [5,10]: score([data],120,e)
