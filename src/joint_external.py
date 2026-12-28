from model import *
import pandas as pd,json
from pathlib import Path
from scipy.spatial.distance import pdist
folder=Path('data/pds')
m=pd.read_csv(folder/'PDSinfo.txt',sep='\t')
m=m[m.Surface=='Rigid']
assert len(m)==m.Trial.nunique()==294 and (m.groupby(['Subject','Vision']).size()==3).all()
meta=pd.read_csv('results/qc.csv')
idx=meta.query("split=='dev' and Vision=='Open' and Surface=='Firm'").index
dev=feat(np.load('data/signals.npy')[idx,0].astype(float))
mu=dev.mean(0);sd=dev.std(0)
def z(x):return (x-mu)/sd
d=np.load('results/ou.npz');libs=[]
f=float(min(json.load(open('results/calibration.json'))['ou'],key=json.load(open('results/calibration.json'))['ou'].get))
assert f in [.005,.01,.02]
for i in [0,1]:
 a=d['A'][:,i];ok=np.isfinite(a).all((1,2))
 if not i:ok &= np.array([margin(p)>0 for p in d['P']])
 b=z(a[ok]);libs.append((b[:,:4,:5].mean(1),b[:,4:]))
def es(x,y):return np.linalg.norm(x-y,axis=1).mean()-pdist(x).sum()/len(x)**2
rows=[];quality=[];motion=[]
for (s,c),g in m.groupby(['Subject','Vision']):
 fs=[]
 for trial in g.itertuples():
  a=pd.read_csv(folder/(trial.Trial+'grf.txt'),sep='\t')
  assert len(a)==6000 and np.allclose(a.Time,np.arange(6000)*.01)
  x=a.COPNET_X.values;w=a.GRFNET_Y.values
  calc=(a.RGRF_Y*a.RCOP_X+a.LGRF_Y*a.LCOP_X)/w
  assert np.isfinite(x).all() and w.min()>0
  quality.append([trial.Trial,w.mean()/(9.81*trial.Mass),np.max(abs(x-calc)),x.std()])
  fs.append(feat(x*100))
  if c=='Open' and trial.Rep==1:
   k=pd.read_csv(folder/(trial.Trial+'mkr.txt'),sep='\t',usecols=['Time','COG_X','COG_Y'])
   assert np.allclose(k.Time,a.Time)
   if not np.isfinite(k).all().all():
    print('missing marker coordinates',trial.Trial)
    continue
   for hz in [.5,1.,2.]:
    filt=butter(4,[.1,hz],fs=100,btype='bandpass',output='sos')
    def bp(v):return sosfiltfilt(filt,v)[500:-500]
    obs=bp(x);base=bp(k.COG_X.values)
    pred=base-k.COG_Y.mean()*bp(a.GRFNET_X.values)/(trial.Mass*9.81)
    motion.append([s,hz,np.corrcoef(obs,base)[0,1],np.corrcoef(obs,pred)[0,1],np.sqrt(np.mean((base-obs)**2))*1000,np.sqrt(np.mean((pred-obs)**2))*1000])
 F=z(np.array(fs))
 for j,y in enumerate(F):
  train=np.delete(F,j,0)
  for i,(lib,samples) in enumerate(libs):
   dist=np.linalg.norm(lib-train[:,:5].mean(0),axis=1)
   pred=samples[np.argsort(dist)[:round(len(lib)*f)]].reshape(-1,13)
   lo,hi=np.quantile(pred,[.025,.975],axis=0)
   rows.append([s,c,j,i,es(pred[:,:5],y[:5]),es(train[:,:5],y[:5]),es(pred[:,6:7],y[6:7]),*(((y>=lo)&(y<=hi)).astype(int))])
v=pd.DataFrame(rows,columns=['id','vision','rep','model','es','emp','tail']+['cov'+str(k) for k in range(13)])
q=pd.DataFrame(quality,columns=['trial','weightRatio','err_m','std_m'])
k=pd.DataFrame(motion,columns='id hz r0 r1 rmse0 rmse1'.split())
for t,name in [(v,'external'),(q,'external_qc'),(k,'kinematics')]:t.to_csv('results/'+name+'.csv',index=False)
print(q.describe(),k.groupby('hz').median())
for c,a in v.groupby('vision'):
 print(c,a.groupby('model')[['es','emp','tail','cov0','cov1','cov6']].mean())
 for name in ['es','tail']:
  z0=a.groupby(['id','model'])[name].mean().unstack()
  diff=(z0[0]-z0[1]).values
  print(name,diff.mean(),np.quantile(np.random.default_rng(223119).choice(diff,(10000,len(diff))).mean(1),[.025,.975]))
contrasts=[]
for c,a in v.groupby('vision'):
 for measure in ['es','tail']:
  w=a.groupby(['id','model'])[measure].mean().unstack()
  delta=(w[0]-w[1]).values
  boot=np.random.default_rng(223119).choice(delta,(10000,len(delta))).mean(axis=1)
  contrasts.append([c,measure,delta.mean(),*np.quantile(boot,[.025,.975,.00625,.99375])])
pd.DataFrame(contrasts,columns='vision endpoint diff low high adjusted_low adjusted_high'.split()).to_csv('results/external_contrasts.csv',index=False)
