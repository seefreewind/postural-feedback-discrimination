from model import *
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier as H
D=np.load('results/formal.npz');P=D['P']
h=pd.read_csv('results/h2.csv')
def work(j):
 p=P[h.g[j]].copy();v=[]
 for n in range(10):
  seed=13000000+30*j+n
  row=[]
  for k in range(3):
   q=p.copy()
   if k==1:q[7:9]=h.ka[j],h.ba[j]
   y,s=run(q,int(k==2),seed+10*(k==2))
   row.append(feat(sosfiltfilt(sos,y[:,0])) if not s[13] else np.full(13,np.nan))
  v.append(row)
 return v
with ThreadPoolExecutor(5) as ex:
 x=np.stack(list(ex.map(work,range(len(h)))))
np.save('results/paired.npy',x)
print('fail',np.isnan(x[:,:,:,0]).sum((0,1)))
rows=[]
for fold in range(4):
 t=h.fold.values==fold
 for train in (0,1):
  z=x[~t][:,:,[train,2]].reshape(-1,13)
  clf=H(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23).fit(z,np.tile([0,1],len(z)//2))
  pred=clf.predict(x[t].reshape(-1,13)).reshape(t.sum(),10,3)
  for g,v in zip(h.g[t],pred):
   rows.append([fold,g,train,*v.mean(0)])
v=pd.DataFrame(rows,columns='fold g train C R I'.split());v.to_csv('results/paired.csv',index=False)
print(v.groupby('train').mean())
d=v[v.train==0].set_index('g');r=v[v.train==1].set_index('g')
for delta in [(r.R-r.I-d.C+d.I)/2,(d.R-d.C)/2,(r.R-r.C)/2]:
 print(delta.mean(),np.quantile(np.random.default_rng(775).choice(delta,(5000,len(delta))).mean(1),[.025,.975]))
