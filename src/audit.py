from model import *
from pathlib import Path
import pandas as pd,hashlib
for f in ['freeze','lock','addition']:
 for line in Path('results/'+f+'.sha256').read_text().splitlines():
  h,path=line.split()
  assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
print('Local design and test hashes verified.')
m=pd.read_csv('results/qc.csv')
assert m.ok.all() and m.Trial.nunique()==1930 and m.Subject.nunique()==163
assert m.groupby('Subject').split.nunique().max()==1
assert m.groupby('split').Subject.nunique().to_dict()=={'test':33,'cal':32,'dev':98}
for v in ('Open','Closed'):
 df=pd.read_csv('corrected/results/ou'+v+'.csv')
 assert set(df.subject)==set(m.query("split=='test'").Subject)
 assert (df.groupby(['subject','model']).size()==3).all()
 print(v,df.groupby('model').ES.mean().to_dict())
D=np.load('results/formal.npz')
assert D['A'].shape==(2048,2,20,28)
pred=np.load('results/recovery.npz')
assert len(pred['g'])==957 and np.isfinite(pred['pred']).all()
p=D['P'][pred['g']]
tiles=np.clip(((p[:,0]/588.6-.4)*4/.6).astype(int),0,3)*4+np.clip(((p[:,4]-.08)*4/.27).astype(int),0,3)
assert all(len(set(pred['fold'][tiles==t]))==1 for t in set(tiles))
c=pd.read_csv('results/confirmed.csv')
for j,r in c.iterrows():
 z=np.load('results/confirmation_%02d.npz'%j)
 t=z['test']
 assert not t[:,:,13].any() and not (t[:,:,10]==0).any()
 assert abs(r.full-((t[0,:,10]>0).mean()+(t[1,:,10]<0).mean())/2)<1e-12
 assert abs(t[1,:,9].mean()*30/z['p'][5]**2-r.KLtest)<1e-7
 for i in (0,1):
  y,s=run(z['p'],i,4000000+5000*j+i*1000)
  assert np.allclose(s,t[i,0,:15])
  assert np.allclose(feat(sosfiltfilt(sos,y[:,0])),t[i,0,15:])
assert c.lo.max()<.30 and c.full.max()==.3095
print('24 independent replay checks and 12 full test statistics verified.')
d=pd.read_csv('results/paired.csv')
a=d[d.train==0].set_index('g');b=d[d.train==1].set_index('g')
assert len(a)==len(b)==627 and np.isclose(((b.R-b.I-a.C+a.I)/2).mean(),.06874003189792664)
e=np.load('results/time_errors.npy')
assert e.shape==(11,2,250,8) and np.isclose(e[:,:,:,5].mean()-e[:,:,:,3].mean(),-.0818181818)
ov=pd.read_csv('results/overlap.csv')
assert len(ov)==48 and (ov.exits==0).all()
assert np.allclose(ov.lower,np.maximum(0,ov.overlap-np.sqrt(np.log(48/.05)/8000)))
assert ov.loc[ov.lower>.30,'seconds'].tolist()==[10,20,30]
v=pd.read_csv('corrected/results/external.csv')
assert len(v)==588 and v.id.nunique()==49 and (v.groupby(['id','vision','model']).size()==3).all()
assert len(pd.read_csv('results/kinematics.csv'))==144
print('Additional overlap, external scores and kinematics checked.')

nc=pd.read_csv('corrected/results/noise_contrasts.csv')
ns=pd.read_csv('corrected/results/noise_scores.csv')
assert len(ns)==(32+33+49)*2*3*8
assert len(nc)==24
for t in nc.itertuples():
 sub=ns[(ns.group==t.group)&(ns.vision==t.vision)]
 a=sub.groupby(['subject','model','pct'])[t.endpoint].mean().unstack([1,2])
 delta=(a[0,t.continuous]-a[1,t.intermittent]).values
 assert np.isclose(delta.mean(),t.diff)
 ci=np.quantile(np.random.default_rng(32034).choice(delta,(20000,len(delta))).mean(1),[.00625,.99375])
 assert np.allclose(ci,[t.adjlo,t.adjhi])
 if t.continuous==50 and (t.endpoint=='moment' or t.intermittent==50):assert t.adjlo<0<t.adjhi
print('All 24 noise contrasts and intervals verified.')
h=pd.read_csv('results/nested.csv')
assert len(h)==627 and (h.holdRaw>h.holdKL).all()
assert np.isclose((1-h.holdKL/h.holdRaw).median(),.3259527)
assert np.isclose((h.klFalse-h.rawFalse).mean(),.001025886)
assert np.allclose(np.load('results/grid1004.npy').mean(0),[.36255032,.36253748,.36215805])
assert np.allclose((np.load('results/baselines.npy')!=np.tile(np.repeat([0,1],12),957)[:,None]).mean(0),[.36455068,.37360676])
from scipy.stats import rankdata
for folder,n in [('results',8),('corrected/results',64)]:
 P=np.load(folder+'/ou.npz')['P']
 for i,j in [(0,11),(1,5)]:
  u,v=[(rankdata(P[:,k])-1)//1024 for k in [i,j]]
  counts=np.histogram2d(u,v,bins=8)[0]
  assert np.count_nonzero(counts)==n and counts.max()==8192//n
direct=pd.read_csv('corrected/results/direct.csv')
assert len(direct)==48
for row in direct.query("design=='original_support'").itertuples():
 q=ns[(ns.group==row.group)&(ns.vision==row.vision)].groupby(['subject','model','pct'])[row.endpoint].mean().unstack([1,2])
 delta=(q[0,50]-q[dict(change=(0,0),vs_I=(1,0),vs_mixI=(1,50))[row.contrast]]).values
 assert np.isclose(row.diff,delta.mean())
 assert np.allclose([row.lo,row.hi],np.quantile(np.random.default_rng(32034).choice(delta,(20000,len(delta))).mean(1),[.00625,.99375]))
assert (direct.query("endpoint=='moment' and contrast=='change'").hi<0).all()
assert (nc.query('continuous==50').adjhi<0).sum()==1
print('Joint sampling, nested losses, resolution, classifiers and paired noise changes verified.')
