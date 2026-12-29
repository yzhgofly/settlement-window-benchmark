"""Extract chart markers in memory. No chart files or point coordinates in logs."""
import io, subprocess, hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects

def chart(stem):
    u='https://www.tieh.fi/pailas/'+stem+'.gif'
    raw=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','45','-A','SettlementBenchmark/1.0 (+https://github.com/yzhgofly/settlement-window-benchmark)',u])
    rgb=np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
    print('CHART',stem,rgb.shape,hashlib.sha256(raw).hexdigest())
    return rgb

def markers(img,col,region):
    x0,x1,y0,y1=region
    hit=np.all(img[y0:y1,x0:x1]==col,axis=-1)
    boxes=find_objects(label(hit,np.ones((3,3)))[0])
    return np.array(sorted((x0+(x.start+x.stop-1)/2,y0+(y.start+y.stop-1)/2) for y,x in boxes if x.stop-x.start>=2 and y.stop-y.start>=2))

def section(n):
    im=chart('timese'+str(n))
    assert im.shape[:2]==[(429,672),(583,680)][n-1] or 660<=im.shape[1]<=700
    right,bottom,zero,span,last,terminal=[(518,342,44,500,527,459),(520,492,38,850,529,785)][n-1]
    pts=markers(im,[255,255,0],(62,last,zero,bottom))
    t=(pts[:,0]-52)*1920/(right-52)
    y=(pts[:,1]-zero)*span/(bottom-zero)
    print('QA',n,len(t),'training',sum(t<=730),'end discrepancy mm',round(y[-1]-terminal,2),'monotone',bool(np.all(np.diff(y)>=0)))
    assert abs(y[-1]-terminal)<6 and np.all(np.diff(t)>0)
    return t,y

if __name__=='__main__':
    for n in (1,2):
        section(n)
        chart('pwp'+str(n)+'_new')
