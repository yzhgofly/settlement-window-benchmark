"""Figures from aggregate outputs only. Preserve simulation seeds in the two source scripts."""
import numpy as np
from pathlib import Path
import matplotlib as mpl
from matplotlib import pyplot as plt,font_manager as fm
font=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fm.fontManager.addfont(font.get_file())
mpl.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'pdf.fonttype':42,'axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3})
out=Path('figures')
out.mkdir(exist_ok=True)
data=[l.split() for l in Path('checks.txt').read_text().splitlines()]
def save(fig,name):
    for ext,dpi in [('png',600),('pdf',300),('jpg',120)]:fig.savefig(out/(name+'.'+ext),dpi=dpi,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
blue,red,grey,light='#13455E','#AD4C23','#71838B','#E1E8EB'
f,axes=plt.subplots(1,2,figsize=(7.1,2.3),layout='constrained')
for ax,delta,label in zip(axes,[[0,0,10,10],[0,-10,-10,-10]],['(a) 第 3 次起偏移 +10','(b) 第 2 次起偏移 -10']):
    t=np.arange(1,5); y=np.array([0,1,12,13])
    ax.plot(t,y,'o--',color=red,label='原读数',lw=1.3)
    ax.plot(t,y-delta,'s-',color=blue,label='扣除候选偏移',lw=1.5,ms=4)
    ax.set(xticks=t,xlabel='观测序号',yticks=[0,5,10,15,20,25],ylim=(-2,26))
    ax.set_title(label,fontsize=10)
    ax.grid(axis='y',color=light);ax.legend(frameon=False,fontsize=8,loc='upper left')
axes[0].set_ylabel('沉降量（示例单位）')
save(f,'ambiguity')
cases={r[1]:np.array(r[2:6],int) for r in data if r[0]=='JUMP'}
order=['clean','plus10','plus20','plus40','minus20','minus40','reload','spike']
A=np.array([cases[k] for k in order]);assert np.all(A.sum(1)==500)
f,ax=plt.subplots(figsize=(7,3.05),layout='constrained')
y=np.arange(len(A));base=np.zeros(len(A))
for i,(c,l) in enumerate(zip([light,blue,'#84B5AD',red],['无需台阶','唯一位置','多个位置','无解'])):
    ax.barh(y,A[:,i],left=base,color=c,height=.72,edgecolor='white',linewidth=.4,label=l)
    for j,v in enumerate(A[:,i]):
        if v>=29:ax.text(base[j]+v/2,j,str(v),color='white' if i in [1,3] else '#142b35',ha='center',va='center',fontsize=8)
    base+=A[:,i]
ax.set(yticks=y,yticklabels=['无异常','+10 mm','+20 mm','+40 mm','-20 mm','-40 mm','再加载','单点尖峰'],xlim=(0,500),xlabel='记录数（每组 500 条）')
ax.invert_yaxis();ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,.98),frameon=False,fontsize=9)
save(f,'classification')
f,ax=plt.subplots(figsize=(7,2.75),layout='constrained')
r=[x for x in data if x[0]=='CHECK4']
for k,l,c,m in [('common40','共同偏移 +40 mm',blue,'o'),('reload','再加载',red,'s'),('clean','无异常',grey,'^')]:
    a=np.array([[int(x[2]),int(x[4])] for x in r if x[1]==k])
    ax.plot(*a.T,label=l,color=c,marker=m,lw=1.5)
    for x,y in a:ax.annotate(str(y),(x,y),xytext=(0,-13 if x==2 and k=='reload' else 7),textcoords='offset points',ha='center',fontsize=9,color=c)
ax.set(xlabel='设定的误差上界（mm）',ylabel='唯一位置记录数',xticks=[2,5,10],ylim=(-15,425),xlim=(1.6,10.5))
ax.grid(axis='y',color=light);ax.legend(frameon=False,fontsize=8,loc='upper right')
save(f,'tolerance')
