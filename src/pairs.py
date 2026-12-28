from model import *
from scipy.optimize import minimize
import pandas as pd
def fit(p,s):
 G=s[[3,4,4,5]].reshape(2,2);r=s[6:8]
 def loss(b):return (s[8]+b@G@b-2*r@b)*30/p[5]**2
 def feasible(b):
  z=p.copy();z[7:9]=b
  return margin(z)-.005
 b=np.linalg.solve(G,r)
 lb=np.array([max(588.6-p[0]+.01,29.43),1.87927]);ub=np.array([1177.2,1.5*np.sqrt(60*588.6)])
 if not ((b>=lb).all() and (b<=ub).all() and feasible(b)>=0):
  L=588.6-p[0]
  candidates=[]
  for start in [p[7:9],[L+20,120],[L+80,180],b]:
   v=minimize(lambda x:loss(x*100),np.clip(start,lb,ub)/100,method='SLSQP',constraints={'type':'ineq','fun':lambda x:feasible(x*100)},bounds=list(zip(lb/100,ub/100)),options={'ftol':1e-9,'maxiter':100})
   if feasible(v.x*100)>=-1e-6:candidates.append(v.x*100)
  if not candidates:return None
  b=min(candidates,key=loss)
 return *b,loss(b)
if __name__=='__main__':
 D=np.load('results/formal.npz');P=D['P'];A=D['A'];rows=[]
 for j,p in enumerate(P):
  if A[j,1,:8,13].any():continue
  s=A[j,1,:8].mean(0)
  if not (.2<=s[0]<=.8 and s[2]>=.05*s[1]):continue
  r=fit(p,s)
  if r is None:continue
  rows.append([j,margin(p)>0,margin(p),s[0],s[2]/s[1],s[2]*30/p[5]**2,*r])
 df=pd.DataFrame(rows,columns='g stable margin off fraction raw ka ba kl'.split())
 df.to_csv('results/opponents.csv',index=False)
 print(df.groupby('stable').kl.describe())
 pairs=[]
 for _,d in df.groupby('stable'):
  d=d.sort_values('kl')
  pairs.append(d.iloc[np.rint(np.array([0,.05,.25,.5,.75,.95])*(len(d)-1)).astype(int)])
 a=pd.concat(pairs)
 assert a.g.nunique()==12
 print(a);a.to_csv('results/pairs.csv',index=False)
