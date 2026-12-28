from model import *
import pandas as pd
from scipy.spatial.distance import pdist
from pathlib import Path
m=pd.read_csv('results/qc.csv')
sig=np.load('data/signals.npy')
dev=feat(sig[m.query("split=='dev' and Vision=='Open' and Surface=='Firm'").index,0].astype(float))
mu,sd=dev.mean(0),dev.std(0)
def z(x):return (x-mu)/sd
def datasets():
 for group in ['cal','test']:
  for (s,c),a in m[(m.split==group)&(m.Surface=='Firm')].groupby(['Subject','Vision']):
   assert len(a)==3
   yield group,s,c,z(feat(sig[a.index,0].astype(float)))
 p=Path('data/pds')
 md=pd.read_csv(p/'PDSinfo.txt',sep='\t')
 for (s,c),a in md[md.Surface=='Rigid'].groupby(['Subject','Vision']):
  f=[feat(pd.read_csv(p/(t+'grf.txt'),sep='\t',usecols=['COPNET_X']).COPNET_X.values*100) for t in a.Trial]
  yield 'pds',s,c,z(np.array(f))
def es(x,y):
 return np.linalg.norm(x-y,axis=1).mean()-pdist(x).sum()/len(x)**2
import json
calibration=json.load(open("results/calibration.json"))["ou"]
retention=float(min(calibration,key=calibration.get))
if __name__=='__main__':
 data=list(datasets())
 d=np.load('results/ou.npz'); stable=np.array([margin(p)>0 for p in d['P']])
 rows=[]
 for frac in [0,10,25,50]:
  A=(d if not frac else np.load('results/mix%d.npz'%frac))['A']
  for i in (0,1):
   ok=np.isfinite(A[:,i]).all((1,2))
   if not i:ok&=stable
   b=z(A[ok,i]);lib=b[:,:4,:5].mean(1)
   for group,s,c,x in data:
    for j,y in enumerate(x):
     dist=np.linalg.norm(lib-np.delete(x,j,0)[:,:5].mean(0),axis=1)
     samples=b[np.argsort(dist)[:round(retention*len(b))],4:].reshape(-1,13)
     rows.append([group,s,c,j,i,frac,es(samples[:,:5],y[:5]),es(samples[:,6:7],y[6:7])])
 v=pd.DataFrame(rows,columns='group subject vision rep model pct score moment'.split())
 v.to_csv('results/noise_scores.csv',index=False)
 for vision in ['Open','Closed']:
  for i in (0,1):
   a=v.query("group=='test' and vision==@vision and pct==0 and model==@i")
   b=pd.read_csv('results/ou'+vision+'.csv').query('model==@i')
   assert np.allclose(a.score,b.ES)
   c=v.query("group=='pds' and vision==@vision and pct==0 and model==@i")
   d=pd.read_csv('results/external.csv').query('model==@i and vision==@vision')
   assert np.allclose(c.score,d.es) and np.allclose(c.moment,d['tail'])
 cal=v.query("group=='cal' and model==0 and pct>0").groupby('pct').moment.mean()
 print('cal',cal)
 best=cal.idxmin()
 print(v.query("group!='cal'").groupby(['group','model','pct'])[['score','moment']].mean())
 out=[]
 for (group,vision),a in v[v.group!='cal'].groupby(['group','vision']):
  for endpoint in ['score','moment']:
   w=a.groupby(['subject','model','pct'])[endpoint].mean().unstack([1,2])
   for p,r in [(best,0),(best,best),(0,0)]:
    diff=(w[0,p]-w[1,r]).values
    boot=np.random.default_rng(32034).choice(diff,(20000,len(diff))).mean(1)
    out.append([group,vision,endpoint,p,r,len(diff),diff.mean(),*np.quantile(boot,[.025,.975,.00625,.99375])])
 r=pd.DataFrame(out,columns='group vision endpoint continuous intermittent n diff low high adjlo adjhi'.split())
 print(r.query('continuous>0 and intermittent==0').to_string(index=False))
 r.to_csv('results/noise_contrasts.csv',index=False)
