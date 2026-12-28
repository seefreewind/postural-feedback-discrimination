import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from scipy.special import expit
from scipy.stats import rankdata
rng=np.random.default_rng(604201)
times=[10,20,30,60,120,180,300]
e=[];rows=[]
for j in range(12):
 a=np.load('results/duration_%02d.npy'%j)
 for u,t in enumerate(times):
  x=a[:,:,u,1:14]
  for i in (0,1):
   rows.append([j,t,i,np.isnan(x[i,:,0]).sum(),np.isnan(x[i,250:,0]).sum()])
 if not np.isfinite(a).all():continue
 def fit(x):
  return H(max_iter=65,max_leaf_nodes=7,l2_regularization=2,random_state=207).fit(x[:,:250].reshape(500,-1),np.repeat([0,1],250))
 err=[]
 for u in range(7):
  x=a[:,:,u,1:14];clf=fit(x)
  score=clf.decision_function(x[:,250:].reshape(500,-1)).reshape(2,250)
  err.append((score>=0)!=np.arange(2)[:,None])
  if u==3:
   s=score.copy()
   rep=(s+np.roll(s,77,1)+np.roll(s,154,1)>=0)!=np.arange(2)[:,None]
 e.append(np.stack(err+[rep],axis=-1))
np.save('results/time_errors.npy',np.array(e))
pd.DataFrame(rows,columns='pair T model all_failed test_failed'.split()).to_csv('results/time_failures.csv',index=False)
e=np.array(e)
print('complete',len(e),'errors',e.mean((0,1,2)))
d=e[:,:,:,5].astype(float)-e[:,:,:,3]
# fixed pairs stratified resampling of parent paths
boot=sum(rng.binomial(250,[(v==1).mean(),(v==-1).mean()],size=(5000,2)) for v in d.reshape(-1,250))
# jointly sample categories to retain covariance
b=sum(rng.multinomial(250,[(v==1).mean(),(v==-1).mean(),(v==0).mean()],size=5000) for v in d.reshape(-1,250))
print('180-60',d.mean(),np.quantile((b[:,0]-b[:,1])/d.size,[.025,.975]))
