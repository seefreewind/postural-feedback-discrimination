from model import *
from scan import params
from scipy.optimize import root
for p in [ref(), *params(6,9201)]:
 k,b,_,_,t,_,_,K,B=p[:9]
 def eq(x):
  z=complex(*x); v=60*z*z+b*z+k-588.6+(K+B*z)*np.exp(-z*t)
  return [v.real,v.imag]
 sol=[root(eq,[0,w]) for w in np.arange(0,35,1.)]
 roots=[r.x[0] for r in sol if np.linalg.norm(r.fun)<1.e-5]
 assert roots and (max(roots)<0)==(margin(p)>0)
 p[5]=0;p[10]=.001
 y,s=run(p,0,0,T=120)
 if abs(max(roots))>.05:
  assert (s[13]==0 and np.max(abs(y[-500:,2]))<.0001)==(margin(p)>0)
print('65 continuous root sign checks passed')
