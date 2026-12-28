from model import *
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from scipy.stats import binomtest
D=np.load('results/formal.npz');P=D['P']
pairs=pd.read_csv('results/pairs.csv')
def data(p,base,n):
 def task(k):
  y,s=run(p,k//n,base+k)
  if s[13]:return np.r_[s,np.full(13,np.nan)]
  return np.r_[s,feat(sosfiltfilt(sos,y[:,0]))]
 with ThreadPoolExecutor(5) as ex:
  return np.stack(list(ex.map(task,range(2*n)))).reshape(2,n,-1)
rows=[]
for j,r in pairs.iterrows():
 p=P[int(r.g)].copy();p[7:9]=r.ka,r.ba
 assert margin(p)>.0049
 train=data(p,5000000+5000*j,500)
 test=data(p,4000000+5000*j,1000)
 np.savez('results/confirmation_%02d.npz'%j,train=train,test=test,p=p)
 labels=np.repeat([0,1],500)
 clf=HGB(max_iter=75,max_leaf_nodes=9,l2_regularization=2,random_state=23).fit(train[:,:,15:].reshape(1000,-1),labels)
 vals=[]
 for i in [0,1]:
  s=test[i];ok=s[:,13]==0
  err=(s[:,10]*(2*i-1)<0)&ok
  n=err.sum()
  lo=beta.ppf(.05/24,n,1001-n) if n else 0
  ce=(clf.predict(s[:,15:])!=i)&ok
  vals.extend([(~ok).sum(),n/1000,lo,ce.mean()])
 rows.append([int(r.g),*vals,np.mean(test[1,:,9])*30/p[5]**2 if not test[1,:,13].any() else np.nan])
 print(rows[-1],flush=True)
df=pd.DataFrame(rows,columns='g failC fullC loC copC failI fullI loI copI KLtest'.split())
for x in ['full','lo','cop']:df[x]=(df[x+'C']+df[x+'I'])/2
df.to_csv('results/confirmed.csv',index=False)
