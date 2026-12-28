from joint_noise import *
v=pd.read_csv('results/noise_scores.csv')
best=v.query("group=='cal' and model==0 and pct>0").groupby('pct').moment.mean().idxmin()
d=np.load('results/ou.npz')
A=np.stack([d['A'],np.load('results/mix%d.npz'%best)['A']])
ok=np.isfinite(A).all((0,2,3,4)) & np.array([margin(p)>0 for p in d['P']])
print('common',ok.sum())
b=z(A[:,ok].transpose(0,2,1,3,4))
lib=b[:,:,:,:4,:5].mean(3)
rows=[]
trials=list(datasets())
for group,s,c,x in trials:
 if group=='cal':continue
 for j,y in enumerate(x):
  dist=np.linalg.norm(lib-np.delete(x,j,0)[:,:5].mean(0),axis=-1)
  for l,pct in enumerate([0,best]):
   for i in (0,1):
    u=b[l,i,np.argsort(dist[l,i])[:20],4:].reshape(-1,13)
    rows.append([group,s,c,j,i,pct,es(u[:,:5],y[:5]),es(u[:,6:7],y[6:7])])
w=pd.DataFrame(rows,columns=v.columns)
out=[]
for design,data in [('original_support',v.query("group!='cal'")),('common',w)]:
 for (group,c),a in data.groupby(['group','vision']):
  for endpoint in ['moment','score']:
   q=a.groupby(['subject','model','pct'])[endpoint].mean().unstack([1,2])
   for label,i,pct in [('change',0,0),('vs_I',1,0),('vs_mixI',1,best)]:
    diff=(q[0,best]-q[i,pct]).values
    ci=np.quantile(np.random.default_rng(32034).choice(diff,(20000,len(diff))).mean(1),[.00625,.99375])
    out.append([design,group,c,endpoint,label,len(diff),diff.mean(),*ci])
r=pd.DataFrame(out,columns='design group vision endpoint contrast n diff lo hi'.split())
r.to_csv('results/direct.csv',index=False)
print(r.query("endpoint=='moment' and (design=='common' or contrast=='change')").round(5).to_string(index=False))
# Empirical comparator, three rotations within each development participant.
for c in ['Open','Closed']:
 X=np.stack([z(feat(sig[a.index,0].astype(float))) for s,a in m.query("split=='dev' and Vision==@c and Surface=='Firm'").groupby('Subject') if len(a)==3])
 Y=X[:,:,:5]; refs=(Y.sum(1,keepdims=True)-Y)/2
 for group in ['test','pds']:
  scores=[]
  for g,s,vision,x in trials:
   if group!=g or c!=vision:continue
   for j,y in enumerate(x):
    dist=np.linalg.norm(refs-np.delete(x,j,0)[:,:5].mean(0),axis=-1)
    ix=dist.min(1).argsort()[:20]
    pred=X[ix,dist.argmin(1)[ix]]
    scores.append([es(pred[:,:5],y[:5]),es(pred[:,6:7],y[6:7])])
  print('empirical',c,group,len(X),len(scores),np.mean(scores,0))
