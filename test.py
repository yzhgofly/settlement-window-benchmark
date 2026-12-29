"""Prospective inputs, retrospective evaluation. No raw records written to output."""
import io, subprocess, hashlib, openpyxl
import numpy as np

def book(url):
    page=url.replace('https://geocase','https://www.geocase')
    raw=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','50',
                                 '-A','SettlementBenchmark/1.0 (+https://github.com/yzhgofly/settlement-window-benchmark)',
                                 '-e',page,page+'/data'])
    print('source',url,hashlib.sha256(raw).hexdigest())
    return openpyxl.load_workbook(io.BytesIO(raw),data_only=True,read_only=True)

a=book('https://geocasehistoriesjournal.org/issues/volume-6-4/settlement-predictions-of-a-trial-embankment-on-ballina-clay')
j=book('https://geocasehistoriesjournal.org/issues/volume-7-1/ex-post-evaluation-of-countermeasures-against-residual-settlement-of-an-ultra-soft-peaty-ground-due-to-test-embankment-loading-a-case-study-in-maizuru-wakasa-expressway-in-japan')
def series(sheet,cols,start,end,level):
    pts={}
    for row in sheet.iter_rows(min_row=2,values_only=True):
        t,s,q=(row[i] for i in cols)
        if t is None or not start<=t<=end or s is None: continue
        assert q==level, (sheet.title,'load change')
        pts[t]=s
    t,y=np.array(sorted(pts.items())).T
    assert t[0]==start and t[-1]==end
    return t-start,1000*(y-y[0])

def models(t,y,x):
    # eight equally spaced intervals within observed history only
    z=np.interp(np.linspace(0,t[-1],9),t,y)
    b,c=np.polyfit(z[:-1],z[1:],1) if np.ptp(z[:-1])>1e-8 else (0.,0.)
    out={'hold':y[-1]}
    if 0<b<1 and c/(1-b)>=y[-1]:
        out['Asaoka']=y[-1]+(c/(1-b)-y[-1])*(1-b**(8*(x/t[-1]-1)))
    valid=(t>0)&(y>0)
    if valid.sum()>=3:
        u=t[valid]
        m,d=np.polyfit(u,u/y[valid],1)
        if m>0 and d>0:
            out['hyperbola']=y[-1]+x/(m*x+d)-t[-1]/(m*t[-1]+d)
    k=np.polyfit(np.log1p(t),y,1)[0]
    out['log']=y[-1]+max(0,k)*np.log((1+x)/(1+t[-1]))
    out['median']=np.median(list(out.values())[1:],axis=0)
    return out

def forecast(t,y,x):
    pred=models(t,y,x)
    # compare each candidate at three earlier, observed endpoints
    loss={}
    for k in range(len(t)-3,len(t)):
        for name,v in models(t[:k],y[:k],t[k]).items():
            loss.setdefault(name,[]).append(abs(y[k]-v))
    eligible=[name for name in pred if len(loss.get(name,[]))==3]
    best=min(eligible,key=lambda n:sum(loss[n]))
    pred['rolling']=pred[best]
    return pred,best

for site,data in [
  ('Ballina',series(a['Fig. 3'],[0,1,2],55,974,61.5)),
  ('KandaA',series(j['Figure 2'],[1,5,3],120,450,10)),
  ('KandaA_matched',series(j['Figure 2'],[1,5,3],120,350,10)),
  ('KandaB',series(j['Figure 2'],[1,6,4],120,350,10)),
  ('Fig5',series(j['Figure 5'],[0,3,2],130,453,4.16))]:
    t,y=data
    print('WINDOW',site,len(t))
    for age in (90,120,150):
        n=sum(t<=age)
        if n<8 or n>=len(t):
            print('SKIP',site,age,n)
            continue
        x=t[n:]
        p,b=forecast(t[:n],y[:n],x)
        print('ORIGIN',site,age,'last observation age',t[n-1],'choice',b,'test n',len(x))
        for name,v in p.items():
            e=v-y[n:]
            print(name,'MAE_mm %.2f end_bias_mm %.2f'%(np.mean(abs(e)),e[-1]))
