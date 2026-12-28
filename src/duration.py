from model import *
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier as H
import pandas as pd
times=[10,20,30,60,120,180,300]
def worker(k):
 y,s=run(p,k//500,8000000+2000*j+k,T=300)
 a=[]
 for t in times:
  if s[13] and s[13]<=100*t:a.append(np.full(27,np.nan));continue
  x=y[:100*t]
  v=sosfiltfilt(sos,x[:,:2].T,axis=-1)
  a.append(np.r_[x[-1,3],feat(v).flatten()])
 return a
rows=[]
for j in range(12):
 p=np.load('results/confirmation_%02d.npz'%j)['p']
 with ThreadPoolExecutor(5) as ex:
  a=np.array(list(ex.map(worker,range(1000)))).reshape(2,500,7,27)
 np.save('results/duration_%02d.npy'%j,a)
 for u,t in enumerate(times):
  X=a[:,:,u]
  for n in [14,27]:
   clf=H(max_iter=65,max_leaf_nodes=7,l2_regularization=2,random_state=207)
   clf.fit(X[:,:250,1:n].reshape(500,-1),np.repeat([0,1],250))
   pred=clf.predict_proba(X[:,250:,1:n].reshape(500,-1))[:,1]
   fail=np.isnan(X[:,250:,0]).flatten()
   err=(pred>=.5)!=np.repeat([0,1],250)
   rows.append([j,t,n,fail.sum(),err[:250].mean(),err[250:].mean(),err.mean()])
pd.DataFrame(rows,columns='pair T n fail errC errI err'.split()).to_csv('results/duration.csv',index=False)
