"""Prospective inputs, retrospective evaluation. No raw records written to output."""
import io, subprocess, hashlib, openpyxl
import numpy as np

def book(url):
    page=url
    raw=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','50',
                                 '-A','SettlementBenchmark/1.0 (+https://github.com/yzhgofly/settlement-window-benchmark)',
                                 '-e',page,page+'/data'])
    print('source',url,hashlib.sha256(raw).hexdigest())
    return openpyxl.load_workbook(io.BytesIO(raw),data_only=True,read_only=True)


from stage import fit
def evaluate(w,sheet,tc,hc,yc,name,cap):
    p={}
    for row in w[sheet].iter_rows(min_row=2,values_only=True):
        tm,h,y=[row[i] for i in [tc,hc,yc]]
        if any(not isinstance(v,(int,float)) for v in [tm,h,y]) or tm>cap:continue
        p[tm]=(h,y*1000)
    t,h,y=np.array([(x,*p[x]) for x in sorted(p)]).T
    if np.any(np.diff(h)<-1e-9):print('SKIP load drop',name);return
    inc=np.diff(h,prepend=0);mask=inc>1e-8
    l=np.r_[0,t[:-1]][mask];r=t[mask];z=inc[mask]
    if h[0]>0:l[0]=0
    assert len(z)>0 and len(y)>4
    for count in [min(len(y),24),min(len(y),48)]:
        ids=np.unique(np.round(np.linspace(0,len(y)-1,count)).astype(int))
        out=[fit(t[ids],y[ids],L,R,z,c,True,s) for L,R,c,s in [(r,r,False,False),(l,r,False,False),(l,r,True,False),(l,r,True,True)]]
        print('FIELD',name,len(y),len(ids),len(z),np.round(out,4).tolist())
try:
    j=book('https://geocasehistoriesjournal.org/issues/volume-7-1/ex-post-evaluation-of-countermeasures-against-residual-settlement-of-an-ultra-soft-peaty-ground-due-to-test-embankment-loading-a-case-study-in-maizuru-wakasa-expressway-in-japan')
    for x in [('Figure 2',1,3,5,'Kanda-A',350),('Figure 2',1,4,6,'Kanda-B',350),('Figure 5',0,2,3,'Fig5',453)]: evaluate(j,*x)
except subprocess.CalledProcessError:print('MISSING Japan')
try:
    a=book('https://geocasehistoriesjournal.org/issues/volume-6-4/settlement-predictions-of-a-trial-embankment-on-ballina-clay')
    evaluate(a,'Fig. 3',0,2,1,'Ballina',974)
except subprocess.CalledProcessError:print('MISSING Australia')
