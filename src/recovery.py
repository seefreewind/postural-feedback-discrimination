from model import *
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
def logit():return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
D=np.load('results/formal.npz');P=D['P'];A=D['A']
g=np.where((A[:,:,:8,13]==0).all((1,2))&np.array([margin(p)>0 for p in P]))[0]
tiles=(4*(P[g,0]/588.6-.4)/.6).astype(int).clip(0,3)*4+(4*(P[g,4]-.08)/.27).astype(int).clip(0,3)
O=pd.read_csv('results/opponents.csv').set_index('g')
F=A[g,:,8:,15:];Y=np.repeat([0,1],12);pred=np.zeros((len(g),24,2))
fold=np.zeros(len(g),int)
for k,(tr,te) in enumerate(GroupKFold(4).split(g,groups=tiles)):
 fold[te]=k
 for j,clf in enumerate([logit(),H(max_iter=100,max_leaf_nodes=12,l2_regularization=2,random_state=23)]):
  cols=[0,1,2,3,4,5,7,9,11] if j==0 else list(range(13))
  x=F.reshape(len(g),24,-1)[:,:,cols];ok=np.isfinite(x).all(2)
  clf.fit(x[tr][ok[tr]],np.tile(Y,(len(tr),1))[ok[tr]])
  pred[te,:,j]=clf.predict_proba(np.nan_to_num(x[te].reshape(-1,len(cols))))[:,1].reshape(-1,24)
pred[~np.isfinite(F.reshape(len(g),24,13)).all(2)]=np.nan
np.savez('results/recovery.npz',pred=pred,g=g,fold=fold)
rng=np.random.default_rng(2179)
def ci(x):
 return np.round([np.mean(x),*np.quantile(rng.choice(x,(5000,len(x))).mean(1),[.025,.975])],5)
print('groups',len(g),'fail',np.isnan(pred[:,:,0]).sum())
for j in (0,1):
 p=pred[:,:,j];e=np.where(np.isnan(p),np.nan,(p>=.5)!=Y)
 print(j,'C,I,total,Brier',ci(np.nanmean(e[:,:12],1)),ci(np.nanmean(e[:,12:],1)),ci(np.nanmean(e,1)),np.nanmean((p-Y)**2))
a=pd.DataFrame(dict(g=g,fold=fold,err=np.nansum(e[:,12:],1),n=np.isfinite(e[:,12:]).sum(1),amp=A[g,1,:8,15].mean(1),tau=P[g,4])).set_index('g').join(O,how='inner')
print('H2 n',len(a))
for adj in (False,True):
 for name in ['off','raw','kl']:
  x=a[[name]].values if name=='off' else np.log(a[[name]].values)
  if adj:x=np.c_[x,np.log(a.amp),a.tau,np.log(a.margin)]
  out=np.zeros(len(a))
  for k in range(4):
   t=a.fold.values!=k;f=logit()
   f.fit(np.vstack([x[t],x[t]]),np.repeat([1,0],t.sum()),logisticregression__sample_weight=np.r_[a.err[t],(a.n-a.err)[t]])
   out[~t]=f.predict_proba(x[~t])[:,1]
  a[name+str(adj)]=-(a.err*np.log(out)+(a.n-a.err)*np.log(1-out))/a.n
  print(adj,name,a[name+str(adj)].mean())
 print('kl minus raw,off',ci((a['kl'+str(adj)]-a['raw'+str(adj)]).values),ci((a['kl'+str(adj)]-a['off'+str(adj)]).values))
a.to_csv('results/h2.csv')
