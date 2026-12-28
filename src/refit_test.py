from model import *
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
D=np.load('results/formal.npz');P=D['P'];A=D['A']
h=pd.read_csv('results/h2.csv')
def work(j):
 p=P[h.g[j]].copy();p[7:9]=h.ka[j],h.ba[j]
 v=[]
 for n in range(12):
  y,s=run(p,0,12000000+12*j+n)
  v.append(feat(sosfiltfilt(sos,y[:,0])) if not s[13] else np.full(13,np.nan))
 return v
with ThreadPoolExecutor(5) as ex:
 x=np.stack(list(ex.map(work,range(len(h)))))
np.save('results/refit.npy',x)
v=A[h.g,1,8:,15:];c=A[h.g,0,8:,15:]
print('refit failures',np.isnan(x[:,:,0]).sum())
rows=[]
for name,t in [('same',c),('refit',x)]:
 for k in range(4):
  tr=h.fold.values!=k
  Z=np.stack([t,v],axis=1).reshape(len(h),24,13)
  clf=H(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23)
  clf.fit(Z[tr].reshape(-1,13),np.tile(np.repeat([0,1],12),tr.sum()))
  pred=clf.predict(Z[~tr].reshape(-1,13)).reshape(-1,24)
  for g,y in zip(h.g[~tr],pred):
   rows.append([name,k,g,y[:12].mean(),1-y[12:].mean()])
df=pd.DataFrame(rows,columns='name fold g C I'.split());df.to_csv('results/refit.csv',index=False)
print(df.groupby('name')[['C','I']].mean())
e=df.assign(err=(df.C+df.I)/2).pivot(index='g',columns='name',values='err')
diff=(e.refit-e.same).values
print('difference',diff.mean(),np.quantile(np.random.default_rng(974).choice(diff,(5000,len(diff))).mean(1),[.025,.975]))
# matching within each held-out tile fold, one-to-one without replacement
for n in (1,5):
 errors=[];cost=[]
 for k in range(4):
  tr=h.fold.values!=k
  z=np.stack([c,v],axis=1);scale=z[tr].reshape(-1,13).std(0)
  a,b=[q[~tr].reshape(-1,13) for q in (c,v)]
  d=cdist(a[:,:n]/scale[:n],b[:,:n]/scale[:n])
  ia,ib=linear_sum_assignment(np.minimum(d,0.25))
  ok=d[ia,ib]<.25;ia=ia[ok];ib=ib[ok]
  clf=H(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23).fit(z[tr].reshape(-1,13),np.tile(np.repeat([0,1],12),tr.sum()))
  errors.extend((clf.predict(a[ia])+1-clf.predict(b[ib]))/2)
  cost.extend(d[ia,ib])
 print(n,len(errors),np.mean(errors),np.mean(cost))
