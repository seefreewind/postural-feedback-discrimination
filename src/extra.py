from model import *
from scipy.spatial.distance import cdist
from scipy.optimize import lsq_linear
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
D=np.load('results/formal.npz');P=D['P'];A=D['A']
d=np.load('results/recovery.npz');g=d['g'];fold=d['fold']
r=[]
for i in (0,1):
 p=P[g];q=np.c_[p[:,:7],p[:,0]+p[:,2],p[:,1]+p[:,3]-p[:,2]*p[:,4]]
 x=A[g,i,8:,15:].mean(1)
 est=q.copy()
 for k in range(4):
  tr=fold!=k;te=~tr
  sd=x[tr].std(0)
  idx=cdist(x[te]/sd,x[tr]/sd).argsort(1)[:,:15]
  est[te]=q[tr][idx].mean(1)
 for j,name in enumerate('Kp Bp Ka Ba tau sigma slope Ksum Beff'.split()):
  if j==6 and not i:continue
  r.append([i,name,np.mean((est[:,j]-q[:,j])**2)**.5/q[:,j].std(),np.corrcoef(est[:,j],q[:,j])[0,1]])
pd.DataFrame(r,columns=['model','parameter','NRMSE','r']).to_csv('results/parameters.csv',index=False)
# reverse constrained search on recalculated histories sampled at integration rate, store design at 100Hz
rows=[]
for j in range(12):
 p=np.load('results/confirmation_%02d.npz'%j)['p']
 def paths(i,start):
  return np.stack([run(p,i,start+100*j+k)[0][:,2:] for k in range(24)])
 for i in (0,1):
  x=paths(i,7100000+20000*i)
  a=p[6];lag=int(round(p[4]*100))
  z=x[:,:-lag]
  target=z@(p[2:4] if i else p[7:9])
  if i:target*=(z[:,:,0]*(z[:,:,1]-a*z[:,:,0])>0)
  opt=[]
  for l in [8,12,16,20,24,28,32,35,lag]:
   w=np.pad(x,((0,0),(l,0),(0,0)))[:,lag:lag+6000-lag]
   for slope in ([a*.5,a,a*1.5] if not i else [0]):
    v=w if i else w*(w[:,:,0]*(w[:,:,1]-slope*w[:,:,0])>0)[:,:,None]
    B=v[:8].reshape(-1,2);t=target[:8].ravel()
    b=lsq_linear(B,t,bounds=([29.43,1.88],[1177.2,281.89])).x
    trial=p.copy();trial[4]=l/100;trial[7:9]=b
    if i and margin(trial)<=0:continue
    res=(target-v@b)**2
    opt.append([res[:8].mean(),res[8:].mean(),l,slope,*b])
  if opt:
   best=min(opt)
   rows.append([j,i,lag,*best])
pd.DataFrame(rows,columns='pair sourceI referenceLag searchMSE testMSE fittedLag slope K B'.split()).to_csv('results/lag.csv',index=False)
