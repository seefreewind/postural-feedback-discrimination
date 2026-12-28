from model import *
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
# Compile a separate simulator, preserving the frozen Gaussian implementation.
src=Path('src/sim.cpp').read_text()
needle='if(p[11]>0){ou='
assert src.count(needle)==1
src=src.replace('std::mt19937_64 rng(seed);','std::mt19937_64 rng(seed),mix(seed+99173211); std::uniform_real_distribution<double> uniform;').replace(needle,'''if(p[9]>0)noise*=sqrt(1-p[9]+(uniform(mix)<.002?p[9]/.002:0.));
   '''+needle)
subprocess.run(['clang++','-x','c++','-std=c++17','-O3','-ffp-contract=off','-dynamiclib','-','-o','src/burst.dylib'],input=src,text=True,check=True)
import model
dll=ct.CDLL('src/burst.dylib')
dll.simulate.argtypes=sim.argtypes;dll.simulate.restype=None
model.sim=dll.simulate
P=np.load('results/ou.npz')['P']
def task(k):
 g,i=divmod(k,2);p=P[g].copy();p[9]=strength
 out=np.full((6,13),np.nan)
 if not i and margin(p)<=0:return out
 for j in range(6):
  y,s=run(p,i,6000000+6*k+j,T=75)
  if not s[13]:out[j]=feat(sosfiltfilt(sos,y[1500:,0]))
 return out
strength=0.
d=np.load('results/ou.npz')['A']
for k in range(12):assert np.allclose(task(k),d[k//2,k%2],equal_nan=True)
for strength in [.1,.25,.5]:
 with ThreadPoolExecutor(5) as ex:
  A=np.stack(list(ex.map(task,range(2*len(P))))).reshape(len(P),2,6,13)
 np.savez('results/mix%d.npz'%round(strength*100),A=A)
 print(strength,np.isfinite(A).all((2,3)).sum(0),flush=True)
