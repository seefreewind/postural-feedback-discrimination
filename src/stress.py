from model import *
from sklearn.ensemble import HistGradientBoostingClassifier as H
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
r=np.load('results/recovery.npz');g=r['g'];fold=r['fold']
d=np.load('results/formal.npz');A=d['A'];P=d['P']
rows=[]
def work(pair):
 j,i=pair;p=P[j].copy()
 if name=='smooth' and not i:p[9]=3
 if name=='deadzone' and i:p[9]=2;p[6]=.001
 if name=='colored':p[11]=.25
 if name=='geometry':p[12]=.9
 y,s=run(p,i,10000000+j*2+i,T=75 if name=='warmup' else 60)
 if s[13]:return np.full(13,np.nan)
 x=sosfiltfilt(sos,y[-6000:,0])
 if name=='measurement':x+=np.random.default_rng(j+i*5000).normal(0,.005,6000)
 return feat(x)
for name in ['base','warmup','smooth','deadzone','colored','geometry','measurement','normalized','spectral']:
 if name in ['base','normalized','spectral']:X=A[g,:,8,15:].copy()
 else:
  with ThreadPoolExecutor(5) as ex:
   X=np.stack(list(ex.map(work,[(j,i) for j in g for i in range(2)]))).reshape(len(g),2,-1)
 for k in range(4):
  tr=fold!=k;te=fold==k
  def transform(x):
   x=x.reshape(-1,13).copy()
   if name=='spectral':return x[:,5:]
   if name=='normalized':
    x[:,1]/=x[:,0];x[:,2:5]-=2*np.log(x[:,:1]);return x[:,1:]
   return x
  clf=H(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23).fit(transform(A[g[tr],:,8:,15:]),np.tile(np.repeat([0,1],12),tr.sum()))
  z=transform(X[te]);pr=clf.predict(z).reshape(-1,2)
  for i in (0,1):
   ok=np.isfinite(X[te,i,0])
   rows.append([name,k,i,len(ok),sum(~ok),sum(pr[ok,i]!=i)])
v=pd.DataFrame(rows,columns='name fold model n failed wrong'.split());v.to_csv('results/stress.csv',index=False)
z=v.groupby(['name','model']).sum();print((z.wrong/(z.n-z.failed)).unstack(),z.failed.unstack())
