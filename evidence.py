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

for k,w in [('A',a),('J',j)]:
    for sheet in w:
        print('META',k,sheet.title,sheet.max_row,sheet.max_column,[str(z)[:65] for z in next(sheet.values)[:10] if isinstance(z,str)])
for tag,ws,T,H,Y in [('A',a['Fig. 3'],0,2,1),('JA',j['Figure 2'],1,3,5),('JB',j['Figure 2'],1,4,6),('JF',j['Figure 5'],0,2,3)]:
    rows=[v for v in list(ws.values)[1:] if type(v[T]) in (int,float)]
    print('INFO',tag,len(rows))
    for Q in [H,Y]:
        x=np.array([(v[T],v[Q]) for v in rows if type(v[Q]) in (int,float)])
        print('STATS',tag,Q,len(x),x.min(0),x.max(0),'up down same',sum(np.diff(x[:,1])>0),sum(np.diff(x[:,1])<0),sum(np.diff(x[:,1])==0),'time duplicate',len(x)-len(set(x[:,0])),'zero_start',x[0,1]==0)
    print('MATCH',tag,sum(v[H]!=None and v[Y]!=None for v in rows))
