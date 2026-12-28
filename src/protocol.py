from model import *
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from scipy.spatial.distance import cdist
D=np.load('results/ou.npz'); P=D['P']; A=D['A']
valid=np.isfinite(A).all((1,2,3));A=A[valid];P=P[valid]
tiles=(4*(P[:,0]/588.6-.4)/.6).astype(int).clip(0,3)*4+(4*(P[:,4]-.08)/.27).astype(int).clip(0,3)
out=[]
for fold,(tr,te) in enumerate(GroupKFold(4).split(P,groups=tiles)):
 # each protocol uses three independent replicates, matching parameters across labels
 for mode in ['shared','partial','free']:
  def make(q):
   rng=np.random.default_rng(12556+fold+len(q))
   if mode=='shared':other=q
   if mode=='free':other=rng.permutation(q)
   if mode=='partial':
    # nearest neighbours in standardized passive mechanics and delay
    x=P[q][:,[0,1,4]];x=(x-x.mean(0))/x.std(0)
    z=cdist(x,x);np.fill_diagonal(z,np.inf)
    other=q[z.argmin(1)]
   return A[q,:,:3],A[other,:,3:]
  tr1,tr2=make(tr);te1,te2=make(te)
  for k in range(4):
   def features(a,b):
    v=np.concatenate([a[:,:,:3-k],b[:,:,:k]],axis=2)
    return np.concatenate([v.mean(2),v.std(2)],axis=-1).reshape(-1,26)
   clf=H(max_iter=80,max_leaf_nodes=9,l2_regularization=3,random_state=99)
   clf.fit(features(tr1,tr2),np.tile([0,1],len(tr)))
   e=(clf.predict(features(te1,te2))!=np.tile([0,1],len(te))).reshape(-1,2)
   out.extend([[fold,mode,k,g,int(c),int(i)] for g,c,i in zip(te,*e.T)])
r=pd.DataFrame(out,columns=['fold','mode','B','g','C','I']);r.to_csv('results/protocol.csv',index=False)
print(len(P),r.groupby(['mode','B'])[['C','I']].mean().mean(axis=1))
