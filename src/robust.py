from model import *
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
import pandas as pd
p=np.load('results/confirmation_06.npz')['p']
print(p)
def work(j):
 out=[]
 for dt in [5,10,20]:
  y,s=run(p,j//1000,19500000+j,T=30,sub=dt,fine=20//dt)
  assert not s[13]
  out.append(expit(-abs(s[10])))
 return out
with ThreadPoolExecutor(3) as ex:v=np.array(list(ex.map(work,range(2000))))
np.save('results/grid1004.npy',v)
print(v.mean(0),v.mean(0)-np.sqrt(np.log(3/.05)/16000))
d=np.load('results/recovery.npz');x=np.load('results/formal.npz')['A'][d['g'],:,8:,15:].reshape(-1,13)
y=np.tile(np.repeat([0,1],12),len(d['g']))
pred=np.zeros((len(y),2))
for k in range(4):
 te=np.repeat(d['fold']==k,24)
 for j,cols in enumerate([list(range(13)),[0,1,2,3,4,5,7,9,11]]):
  model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)) if j==0 else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23)
  model.fit(x[~te][:,cols],y[~te]);pred[te,j]=model.predict(x[te][:,cols])
print('logistic13,tree9',(pred!=y[:,None]).mean(0))
np.save('results/baselines.npy',pred)
