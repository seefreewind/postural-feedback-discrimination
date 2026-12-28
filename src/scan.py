from model import *
from scipy.stats import qmc
from concurrent.futures import ThreadPoolExecutor
import time,sys
def params(n,seed):
 U=qmc.Sobol(7,seed=seed).random_base2(n)
 P=[]
 for u in U:
  kp=(.4+.6*u[0])*588.6; bp=(.01+.49*u[1])*np.sqrt(60*588.6)
  a=(-bp-np.sqrt(bp*bp+240*(588.6-kp)))/120*(.5+.5*int(3*u[2]))
  ka=(.05+1.95*u[3])*588.6;ba=(.01+1.49*u[4])*np.sqrt(60*588.6)
  P.append([kp,bp,ka,ba,.002*round(40+135*u[5]),.04*10**(1.3*u[6]),a,ka,ba,0,0,0,1])
 return np.array(P)
def converge(P):
 V=[]
 for j,p in enumerate(P):
  for i in (0,1):
   for sub in [5,10,20]:
    y,s=run(p,i,88300+j,T=60,sub=sub,fine=20//sub)
    V.append([j,i,sub,s[13],s[0],s[2],s[11],s[14],*feat(sosfiltfilt(sos,y[:,0]))[:5]])
 v=np.array(V).reshape(-1,3,13);np.save('results/convergence.npy',v)
 v=v[(v[:,:,3]==0).all(1)]
 print('grid complete',len(v),'max balance err',v[:,:,7].max())
 for k in (0,1):
  a,b=v[:,k,4:].copy(),v[:,k+1,4:].copy()
  a[:,-3:]=np.exp(a[:,-3:]);b[:,-3:]=np.exp(b[:,-3:])
  print('rel',np.median(abs(a-b)/np.maximum(abs(b),1e-10),axis=0))
def scan(P,N,base,name):
 start=time.time()
 def task(k):
  g,i=divmod(k,2);p=P[g];rows=[]
  for j in range(N):
   y,s=run(p,i,base+k*N+j)
   f=feat(sosfiltfilt(sos,y[:,0])) if not s[13] else np.full(13,np.nan)
   rows.append(np.r_[s,f])
  return np.array(rows)
 with ThreadPoolExecutor(5) as ex:
  A=np.stack(list(ex.map(task,range(len(P)*2)))).reshape(len(P),2,N,-1)
 np.savez('results/'+name+'.npz',P=P,A=A)
 for i in (0,1):
  v=A[:,i]; valid=(v[:,:,13]==0).all(1)
  m=v[valid].mean(axis=1)
  print(name,i,'survive',valid.sum(),'nondeg',sum((m[:,0]>=.2)&(m[:,0]<=.8)&(m[:,2]>=.05*m[:,1])),'rms speed',np.quantile(v[v[:,:,13]==0][:,15:17],[.05,.5,.95],axis=0))
  if i==0:print('positive margin',sum(margin(p)>0 for p in P),'stable but fail',sum(margin(p)>0 and not ok for p,ok in zip(P,valid)))
 print('seconds',time.time()-start)
if __name__=='__main__':
 P=params(8,406)
 converge([p for p in P if margin(p)>.025][:16])
 scan(P,10,120000,'pilot')
