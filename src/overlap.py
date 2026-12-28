from model import *
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
rows=[]
def test(k):
 i=k//500
 y,s=run(p,i,15000000+j*1000+k,T=t)
 return s[10],s[13]
for j in range(12):
 d=np.load('results/confirmation_%02d.npz'%j)
 p=d['p']
 with ThreadPoolExecutor(5) as ex:
  for t in (10,20,30,60):
   a=np.array(list(ex.map(test,range(1000))))
   q=expit(-abs(a[:,0]))
   q[a[:,1]>0]=0
   lo=max(0,q.mean()-.5*np.sqrt(np.log(48/.05)/(2*len(q))))
   rows.append([j,t,(a[:,1]>0).sum(),q.mean(),lo])
v=pd.DataFrame(rows,columns='pair seconds exits overlap lower'.split())
v.to_csv('results/overlap.csv',index=False)
print(v.groupby('seconds').agg({'exits':'sum','overlap':['max','mean'],'lower':'max'}));print(v[v.lower>=.3])
