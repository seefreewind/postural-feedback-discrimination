import ctypes as ct
import numpy as np
from scipy.signal import butter,sosfiltfilt
lib=ct.CDLL('src/sim.dylib')
sim=lib.simulate
A=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
sim.argtypes=[A,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_ulonglong,A,A]
sim.restype=None
sos=butter(4,10,fs=100,output='sos')
def run(p,i,seed,T=60,sub=10,fine=1):
 y=np.full((int(T*100),4),np.nan)
 s=np.zeros(15)
 sim(np.ascontiguousarray(p,dtype=float),i,len(y),sub,fine,int(seed),y,s)
 return y,s
def ref():
 return np.array([471,4,.25*588.6,10,.2,.2,-.4,.8*588.6,270,0,0,0,1.])
def margin(p):
 # first loss of stability from delay zero. solve unit-gain crossing in frequency.
 kp,bp,_,_,tau,_,_,ka,ba=p[:9];J=60*p[12]**2;L=588.6*p[12]-kp
 if ka<=L:return -1.
 b=2*J*L+bp**2-ba**2
 w=np.sqrt((-b+np.sqrt(b*b+4*J*J*(ka**2-L**2)))/(2*J*J))
 return (np.arctan2(w*ba,ka)+np.arctan2(w*bp,L+J*w*w))/w-tau
def feat(X):
 x=X-X.mean(axis=-1,keepdims=True)
 d=np.diff(x,axis=-1)
 f=np.fft.rfftfreq(x.shape[-1],.01)
 a=np.abs(np.fft.rfft(x,axis=-1)/x.shape[-1])**2*2
 powers=[a[..., (f>=lo)&(f<hi)].sum(axis=-1) for lo,hi in [(.05,.5),(.5,2),(2,5)]]
 sd=x.std(axis=-1)
 feats=[sd,np.abs(d).mean(axis=-1)*100,*[np.log(v+1e-14) for v in powers]]
 for lag in (10,50,100,200):
  z=x[...,lag:]-x[...,:-lag]
  feats.extend([(x[...,lag:]*x[...,:-lag]).mean(axis=-1)/(sd**2+1e-20),np.mean(z**4,axis=-1)/(np.mean(z*z,axis=-1)**2+1e-20)])
 return np.stack(feats,axis=-1)
