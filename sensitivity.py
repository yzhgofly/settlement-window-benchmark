"""Exploratory checks after the pilot. No independent confirmation claimed."""
import numpy as np
from test import a,j,series,forecast

for site,data in [
  ('Fig5_unload',series(j['Figure 5'],[0,3,2],598,2356,7.51)),
  ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
  ('KandaA',series(j['Figure 2'],[1,5,3],120,350,10)),
  ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
  ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16))]:
    time,s=data
    for age in (90,120,150):
        n=sum(time<=age)
        if n<8: continue
        t,y=time[:n],s[:n]
        u=t[-1]
        # 60 days ahead from last observation, interpolated target only
        if time[-1]<u+60: continue
        x=np.array([u+60,time[-1]])
        truth=np.interp(x,time,s)
        pred,chosen=forecast(t,y,x)
        valid=(t>0)&(y>0)
        b,inter=np.polyfit(np.log(t[valid]),np.log(y[valid]),1)
        pred['power']=y[-1]*(x/u)**b
        r,q=np.interp([u/4,u/2],t,y)
        print('CHECK',site,age,'gap',time[np.searchsorted(time,x[0])]-time[np.searchsorted(time,x[0])-1] if x[0] not in time else 0)
        for lag in (0,30,120):
            for family in ('H','E'):
                for tau in (30,120,480):
                    v=(t+lag)/tau
                    null=v/(1+v) if family=='H' else 1-np.exp(-v)
                    null=null-null[0]
                    knots=np.array([u/4,u/2,u])
                    s0,s1=np.diff(np.interp(knots,t,null))/np.diff(np.log(knots+1))
                    print('NULL',site,age,lag,family,tau,int(s1>s0))
        for offset in (1,7,30):
            z=np.log(np.array([u/4,u/2,u])+offset)
            m0,m1=np.diff([r,q,y[-1]])/np.diff(z)
            pred['tail'+str(offset)]=y[-1]+m1*(np.log(x+offset)-z[-1])
            print('slope-up',offset,int(m1>m0))
        pred['linearTail']=y[-1]+(y[-1]-q)*2*(x/u-1)
        for name,v in pred.items():
            print('bias',name,'%.1f %.1f'%tuple(v-truth))
