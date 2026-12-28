from model import *
import pandas as pd
from scipy.spatial.distance import cdist,pdist
from pathlib import Path
import json,sys
locked='test' in sys.argv
m=pd.read_csv('results/qc.csv')
x=np.load('data/signals.npy',mmap_mode='r')
records={}
for (s,c),v in m[m.ok & (m.Surface=='Firm') & m.split.isin(['dev','test' if locked else 'cal'])].groupby(['Subject','Vision']):
 if len(v)==3:records[s,c]=feat(x[v.index,0].astype(float))
ids=lambda name:sorted(m[m.split==name].Subject.unique())
dev=np.concatenate([records[s,'Open'] for s in ids('dev')])
scale=dev.std(axis=0);mu=dev.mean(axis=0)
def z(a):return (a-mu)/scale
def library(name):
 d=np.load('results/'+name+'.npz')
 a=d['A'] if name=='ou' else d['A'][:,:,:6,15:]
 out=[]
 for i in (0,1):
  ok=np.isfinite(a[:,i]).all((1,2))
  if not i:ok&=np.array([margin(p)>0 for p in d['P']])
  v=z(a[ok,i])
  out.append((v[:,:4,:5].mean(1),v[:,4:,:],d['P'][ok]))
 return out
def score(samples,obs):
 # empirical predictive energy score
 x=samples[:,:5]
 return np.linalg.norm(x-obs[:5],axis=1).mean()-pdist(x).sum()/len(x)**2
def posterior(L,train,f):
 dist=np.linalg.norm(L[0]-train[:,:5].mean(0),axis=1)
 return np.argsort(dist)[:round(len(dist)*f)]
def evaluate(lib,split,f,cond):
 rows=[]
 for s in ids(split):
  if (s,cond) not in records:continue
  a=z(records[s,cond])
  for j,y in enumerate(a):
   train=np.delete(a,j,0)
   for i,L in enumerate(lib):
    r=posterior(L,train,f)
    samples=L[1][r].reshape(-1,13)
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    rows.append([s,j,i,cond,score(samples,y),score(train,y),*(((y>=lo)&(y<=hi)).astype(int)),*np.mean(samples-y,axis=0)])
 return pd.DataFrame(rows,columns=['subject','repeat','model','vision','ES','emp']+['cov'+str(i) for i in range(13)]+['bias'+str(i) for i in range(13)])
def summary(df):
 v=df.groupby(['subject','model']).ES.mean().unstack()
 e=df.groupby('subject').emp.mean()
 d=(v[0]-v[1]).values
 rng=np.random.default_rng(83620)
 print('n',len(v),'C I empirical',v[0].mean(),v[1].mean(),e.mean(),'diff',d.mean(),np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975]))
 print(df.groupby('model')[['cov0','cov1','cov5','cov6','cov7','cov8','cov9','cov10','bias0','bias1']].mean().round(3).to_string())
def transfer(lib,f,split):
 # developmental mean displacement between posterior parameter centroids
 rows=[]
 for i,L in enumerate(lib):
  theta=L[2][:,[0,1,2,3,4,5,6,11]].copy()
  theta=(theta-theta.mean(0))/np.maximum(theta.std(0),1e-9)
  if i==0:theta[:,6]=0
  def est(s,c):return theta[posterior(L,z(records[s,c]),f)].mean(0)
  change=np.mean([est(s,'Closed')-est(s,'Open') for s in ids('dev') if (s,'Closed') in records],axis=0)
  for s in ids(split):
   if (s,'Closed') not in records:continue
   idx=posterior(L,z(records[s,'Open']),f)
   alt=cdist(theta[idx]+change,theta).argmin(1)
   for move,r in enumerate([idx,alt]):
    pred=L[1][r].reshape(-1,13)
    rows.append([s,i,move,np.mean([score(pred,y) for y in z(records[s,'Closed'])])])
 return pd.DataFrame(rows,columns=['subject','model','move','ES'])
path=Path('results/calibration.json')
if not locked:
 cal={}
 for name in ['ou','formal']:
  L=library(name);cal[name]={}
  for f in [.005,.01,.02]:
   df=evaluate(L,'cal',f,'Open');cal[name][str(f)]=df.ES.mean()
 print(cal)
 path.write_text(json.dumps(cal,indent=2))
else:
 cal=json.loads(path.read_text())
 for name in ['ou','formal']:
  L=library(name);f=float(min(cal[name],key=cal[name].get))
  print(name,f)
  for c in ['Open','Closed']:
   v=evaluate(L,'test',f,c);summary(v)
   v.to_csv('results/'+name+c+'.csv',index=False)
  if name=='ou':
   t=transfer(L,f,'test');print(t.groupby(['model','move']).ES.mean())
   t.to_csv('results/transfer.csv',index=False)
