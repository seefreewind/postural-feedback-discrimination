from model import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
mpl.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.titlesize':10,'legend.fontsize':8,'axes.titleweight':'bold','legend.frameon':False,'svg.fonttype':'none','axes.labelcolor':'#203340','axes.edgecolor':'#526674','xtick.color':'#354754','ytick.color':'#354754','axes.titlelocation':'left'})
C,I,R,G='#2864a1','#bb5125','#008476','#748495'
def new(w=8,h=3,n=2):
 return plt.subplots(1,n,figsize=(w,h),layout='constrained')
def save(num):
 f=plt.gcf();path='figures/Fig'+str(num)
 for ext in ('png','svg'):f.savefig(path+'.'+ext,dpi=330)
 f.savefig('results/preview%d.png'%num,dpi=100)
 plt.close(f)
pairs=pd.read_csv('results/pairs.csv')
test=pd.read_csv('results/confirmed.csv')
f,axes=plt.subplots(2,2,figsize=(8,5.7),layout='constrained')
a,b,c,d=axes.flat
# median rank, stable stratum
p=np.load('results/confirmation_09.npz')['p']
y,s=run(p,1,4045000)
z=y[:,2:];on=z[:,0]*(z[:,1]-p[6]*z[:,0])>0
for val,col,l in [(True,I,'On'),(False,G,'Off')]:
 a.scatter(*(1000*z[on==val]).T,s=1,color=col,label=l,alpha=.6)
a.legend(markerscale=4);a.set(xlabel='Delayed angle (mrad)',ylabel='Velocity (mrad/s)',title='a   Intermittent switching')
t=np.arange(6000)/100
for v,col,l in [(z@p[2:4],G,'Same gains'),(z@p[7:9],C,'Refitted'),((z@p[2:4])*on,I,'Intermittent')]:
 b.plot(t[:500],v[:500],color=col,lw=1,label=l)
b.set(xlabel='Time of delayed state (s)',ylabel='PD command (N m)',title='b   Commands on a common history')
b.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02),columnspacing=.7,handlelength=1)
b.margins(y=.24)
v=np.load('results/confirmation_09.npz')['test']
for i,col,l in [(0,C,'Continuous'),(1,I,'Intermittent')]:
 c.hist(v[i,:,15],bins=np.linspace(v[:,:,15].min(),v[:,:,15].max(),27),histtype='step',density=True,lw=1.6,color=col,label=l)
c.set(xlabel='COP standard deviation (cm)',ylabel='Density (1/cm)',title='c   Independently generated COP')
c.legend()
x=np.arange(12);u=test.sort_values('KLtest')
d.plot(x,u.full,'o-',ms=4,color=R,label='Full path')
d.plot(x,u.cop,'s-',ms=4,color=I,label='COP summaries')
d.scatter(x,.5*np.maximum(0,1-np.sqrt(u.KLtest/2)),marker='x',color=G,label='Plug-in bound')
d.vlines(x,u.lo,u.full,color=R)
d.axhline(.3,color=G,lw=.7,ls=':')
d.scatter(x,u.lo,marker='_',color=R,s=28,label='Simultaneous lower limit')
d.set(xlabel='Pair rank by test divergence',ylabel='Error probability',title='d   Fixed-pair discrimination',xticks=[0,3,6,9,11],xticklabels=[1,4,7,10,12],ylim=(-.035,.58))
d.legend(loc="upper right",fontsize=7)
save(1)
D=np.load('results/formal.npz');P=D['P'];A=D['A']
f,axes=new(9,3,3)
o=pd.read_csv('results/opponents.csv')
for a,mask,t in zip(axes,[np.array([margin(p)>0 for p in P]),(A[:,1,:,13]==0).all(1),np.isin(np.arange(len(P)),o.g)],['a   Linear stability','b   Survival over 60 s','c   Eligible for refitting']):
 im=a.hexbin(P[:,4]*1000,P[:,2]/588.6,C=mask.astype(float),gridsize=(9,7),reduce_C_function=np.mean,cmap='viridis',vmin=0,vmax=1)
 a.set(xlabel='Delay (ms)',title=t)
axes[0].set_ylabel('Active stiffness / mgh')
f.colorbar(im,ax=axes,label='Fraction of parameter sets',shrink=.8)
save(2)
h=pd.read_csv('results/nested.csv')
f,(a,b)=new()
a.loglog(h.holdRaw,h.holdKL,'.',alpha=.5,color=C,ms=4)
a.plot([.5,4e5],[.5,4e5],'--',color=G,lw=1)
a.set(xlabel='Same-gain divergence',ylabel='Refitted divergence',title='a   Gain compensation')
for j,l in enumerate(['off','raw','kl']):
 for k,col in enumerate([G,R]):
  z=h[l+str(bool(k))];b.scatter(z.mean(),j+.19*k,color=col,s=38,label=('Unadjusted','Adjusted')[k] if not j else None)
b.set(yticks=[.1,1.1,2.1],yticklabels=['Off fraction','Same-gain KL','Residual KL'],xlabel='Held-out log loss',title='b   Predicting COP errors',ylim=(-.35,3.05))
b.legend(ncol=2,loc='upper center');save(3)
e=np.load('results/time_errors.npy')
f,(a,b)=new()
t=[10,20,30,60,120,180,300]
for v in e.mean((1,2)):a.plot(t,v[:7],lw=.8,color=G,alpha=.5)
a.plot(t,e.mean((0,1,2))[:7],'-o',color=I,ms=4,label='Mean of 11 pairs')
a.set(xscale='log',xticks=t,xticklabels=t,xlabel='Continuous recording (s)',ylabel='Balanced error',title='a   Duration and COP error',ylim=(0,.63))
a.legend(loc='upper right')
v=e.mean((1,2))[:,[3,5,7]]
for r in v:b.plot([0,1,2],r,color=G,alpha=.5,lw=.8)
b.plot(v.mean(0),'-o',color=R)
b.set(xticks=[0,1,2],xticklabels=['60 s','180 s','3 × 60 s'],ylabel='Balanced error',title='b   Continuous and repeated records')
save(4)
f,(a,b)=new()
for i,cnd in enumerate(['Open','Closed']):
 v=pd.read_csv('corrected/results/ou'+cnd+'.csv')
 w=v.groupby(['subject','model']).ES.mean().unstack()
 z=(w[0]-w[1]).values
 r=np.random.default_rng(83620);lo,hi=np.quantile(r.choice(z,(10000,len(z))).mean(1),[.025,.975])
 a.scatter(z,i+r.uniform(-.12,.12,len(z)),s=13,color=G,alpha=.55)
 a.errorbar(z.mean(),i+.21,xerr=[[z.mean()-lo],[hi-z.mean()]],color=R,fmt='D',capsize=3)
a.axvline(0,ls='--',lw=1,color=G)
a.set(yticks=[0,1],yticklabels=['Eyes open','Eyes closed'],xlabel='Energy score difference (C − I)',title='a   Held-out participants',ylim=(-.35,1.53))
v=pd.read_csv('corrected/results/ouOpen.csv')
for i,col,l in [(0,C,'Continuous'),(1,I,'Intermittent')]:
 w=v[v.model==i];b.bar(np.arange(4)+.34*i,[w['cov'+str(k)].mean() for k in [0,1,5,6]],.32,color=col,label=l)
b.axhline(.95,color=G,ls='--',lw=1)
b.set(xticks=np.arange(4)+.17,xticklabels=['SD','Speed','ACF','M₄'],ylim=(0,1),ylabel='95% interval coverage',title='b   Eyes-open predictive checks')
b.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.14))
save(5)
f,(a,b)=new()
ov=pd.read_csv('results/overlap.csv')
for j,w in ov.groupby('pair'):
 if j!=6:a.plot(w.seconds,w.lower,color=G,lw=.8,alpha=.5)
w=ov[ov.pair==6]
a.plot(w.seconds,w.overlap,'o-',color=R,ms=4,label='Set 1004 estimate')
a.plot(w.seconds,w.lower,'s--',color=C,ms=4,label='Set 1004 lower limit')
a.axhline(.30,ls=':',color=I)
a.set(ylim=(-.015,.51),xticks=[10,20,30,60],ylabel='Full-path error probability',xlabel='Recording duration (s)',title='a   Posterior overlap')
a.legend(loc='center right',bbox_to_anchor=(1,.37))
v=pd.read_csv('corrected/results/external.csv')
for j,cnd in enumerate(['Closed','Open']):
 z=v[v.vision==cnd].groupby(['id','model']).es.mean().unstack()
 s=(z[0]-z[1]).values
 rng=np.random.default_rng(223119)
 lo,hi=np.quantile(rng.choice(s,(10000,len(s))).mean(1),[.025,.975])
 b.scatter(s,j+rng.uniform(-.12,.12,len(s)),s=12,color=G,alpha=.58)
 b.errorbar(s.mean(),j+.21,xerr=[[s.mean()-lo],[hi-s.mean()]],color=R,fmt='D',capsize=3)
b.axvline(0,ls='--',lw=1,color=G)
b.set(yticks=[0,1],yticklabels=['Eyes closed','Eyes open'],xlabel='Energy score difference (C − I)',title='b   Second collection (49 participants)',ylim=(-.35,1.53))
save(6)
