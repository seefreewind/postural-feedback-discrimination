from scan import *
import pandas as pd
m=pd.read_csv('results/qc.csv')
x=np.load('data/signals.npy',mmap_mode='r')
dev=m.query("split=='dev' and Surface=='Firm' and Vision=='Open'")
F=feat(x[dev.index,0].astype(float))
print('dev',np.round(np.median(F,axis=0),3))
P=params(8,517)
for t in [0,.03,.1,.25,.5,1]:
 for i in (0,1):
  V=[]
  for j,p in enumerate(P):
   p[11]=t
   y,s=run(p,i,1020000+j,T=75)
   if s[13] or (not i and margin(p)<=0):continue
   f=feat(sosfiltfilt(sos,y[1500:,0]))
   V.append(f)
  v=np.stack(V)
  z=(v[:,:5]-np.median(F[:,:5],axis=0))/F[:,:5].std(0)
  print(t,i,len(v),np.round(np.median(v,axis=0)[:7],2),np.round(np.quantile(np.linalg.norm(z,axis=1),[.05,.5]),2))
