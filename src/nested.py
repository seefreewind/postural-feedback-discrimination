from model import *
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
a=pd.read_csv('results/h2.csv')
d=np.load('results/formal.npz');s=d['A'][a.g,1,8:].mean(1);p=d['P'][a.g]
assert (s[:,13]==0).all()
b=a[['ka','ba']].values
a['holdKL']=30*(s[:,8]+np.einsum('ij,ijk,ik->i',b,s[:,[3,4,4,5]].reshape(-1,2,2),b)-2*(s[:,6:8]*b).sum(1))/p[:,5]**2
a['holdRaw']=30*s[:,2]/p[:,5]**2
print('held reduction',np.quantile(1-a.holdKL/a.holdRaw,[.25,.5,.75]),sum(a.holdKL<a.holdRaw))
r=np.load('results/recovery.npz')
g=r['g'];fold=r['fold'];x=d['A'][g,:,8:,15:]
assert np.isfinite(x).all()
idx=pd.Index(g).get_indexer(a.g);assert (idx>=0).all()
for outer in range(4):
 train=a.fold.values!=outer; counts=np.full(len(g),-1)
 for inner in range(4):
  if inner==outer:continue
  sub=(fold!=outer)&(fold!=inner)
  clf=H(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23)
  clf.fit(x[sub].reshape(-1,13),np.tile(np.repeat([0,1],12),sub.sum()))
  counts[fold==inner]=(clf.predict(x[fold==inner,1].reshape(-1,13)).reshape(-1,12)==0).sum(1)
 y=counts[idx[train]];assert (y>=0).all()
 for adj in [False,True]:
  for col in ['off','raw','kl']:
   z=a[[col]].values
   if col!='off':z=np.log(z)
   if adj:z=np.c_[z,np.log(a.amp),a.tau,np.log(a.margin)]
   f=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
   f.fit(np.tile(z[train],(2,1)),np.repeat([1,0],len(y)),logisticregression__sample_weight=np.r_[y,12-y])
   pr=f.predict_proba(z[~train])[:,1]
   e=a.err.values[~train]/12
   a.loc[~train,col+str(adj)]=-e*np.log(pr)-(1-e)*np.log1p(-pr)
for adj in ['False','True']:
 print(a[['off'+adj,'raw'+adj,'kl'+adj]].mean())
 for key in ['raw','off']:
  v=a['kl'+adj]-a[key+adj]
  print(key,v.mean(),np.quantile(np.random.default_rng(2179).choice(v,(5000,len(v))).mean(1),[.025,.975]))
a.to_csv('results/nested.csv',index=False)
