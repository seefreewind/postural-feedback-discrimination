from scan import *
P=params(13,74538)
u=qmc.Sobol(2,seed=864).random_base2(13)
P[:,11]=.1*12**u[:,0]
P[:,5]=.1*20**u[:,1]
def task(k):
 g,i=divmod(k,2)
 p=P[g]
 out=np.full((6,13),np.nan)
 if not i and margin(p)<=0:return out
 for j in range(6):
  y,s=run(p,i,6000000+6*k+j,T=75)
  if not s[13]:out[j]=feat(sosfiltfilt(sos,y[1500:,0]))
 return out
with ThreadPoolExecutor(5) as ex:
 A=np.stack(list(ex.map(task,range(2*len(P))))).reshape(len(P),2,6,13)
np.savez('results/ou.npz',P=P,A=A)
print('complete per class',np.isfinite(A).all((2,3)).sum(0))
