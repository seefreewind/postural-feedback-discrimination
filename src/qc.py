from zipfile import ZipFile
import hashlib,io,re
import numpy as np,pandas as pd
from pathlib import Path
z=ZipFile('data/hbedb.zip')
files={p.split('/')[-1]:p for p in z.namelist()}
sha={n:h for h,n in (l.split() for l in open('data/SHA256SUMS.txt'))}
def read(n):
 b=z.read(files[n])
 assert hashlib.sha256(b).hexdigest()==sha[n],n
 return b
m=pd.read_csv(io.BytesIO(read('BDSinfo.txt')),sep='\t',encoding='latin1',usecols=['Subject','Trial','Vision','Surface','Age','AgeGroup','Height','Weight'])
assert len(m)==m.Trial.nunique()==1930 and m.Subject.nunique()==163
assert set(m.Trial)=={x[:-4] for x in files if x.endswith('.dat')}
s=m.groupby('Subject').agg(n=('Trial','size'),age=('Age','first'),group=('AgeGroup','first'))
rng=np.random.default_rng(452670)
s['u']=rng.uniform(size=len(s))
s=s.sort_values(['n','group','u'])
s['split']=np.array(['dev','test','dev','cal','dev']*33)[:len(s)]
s=s.sort_index().drop(columns='u')
print(pd.crosstab(s['group'],s.split),s.groupby('split').size())
out=Path('results/split.csv')
if out.exists(): assert out.read_text()==s.to_csv()
else: out.write_text(s.to_csv())
m=m.join(s.split,on='Subject')
R=[]; X=[]
for t,w in zip(m.Trial,m.Weight):
 lines=read(t+'.hea').decode('latin1').splitlines()
 assert lines[0].split()==[t,'8','100','6000']
 pars=[l.split() for l in lines[1:9]]
 assert [p[-1] for p in pars]==['Fx','Fy','Fz','Mx','My','Mz','COPx','COPy']
 assert [p[2].split('/')[-1] for p in pars]==['N']*3+['Nm']*3+['cm']*2
 assert all(p[1]=='32' for p in pars)
 gain,base=np.array([re.split('[()]',p[2])[:2] for p in pars],float).T
 raw=np.frombuffer(read(t+'.dat'),'<i4').reshape(6000,8)
 x=(raw-base)/gain
 fx,fy,fz,mx,my,mz,ap,ml=x.T
 R.append([np.isfinite(x).all(),fz.min(),fz.mean()/9.81/w,max(abs(ap+100*my/fz)),max(abs(ml-100*mx/fz)),np.max(np.abs(raw.astype(float)))>=2147483647,ap.std(),np.mean(abs(np.diff(ap)))*100])
 X.append(x[:,[6,7,0,2]].T.astype('f'))
r=pd.concat([m,pd.DataFrame(R,columns=['finite','minFz','weight_ratio','ap_err_cm','ml_err_cm','rail','rms','speed'])],axis=1)
r['ok']=r.finite & (r.minFz>0)& r.weight_ratio.between(.85,1.15)&(r.ap_err_cm<.001)&(r.ml_err_cm<.001)&(r.rms>0)
print(r[['minFz','weight_ratio','ap_err_cm','ml_err_cm','rail','ok']].describe(include='all'))
print('fail',(~r.ok).sum(), 'rail',r.rail.sum())
print(r.query('split=="dev"').groupby(['Vision','Surface'])[['rms','speed']].quantile([.05,.5,.95]))
r.to_csv('results/qc.csv',index=False)
np.save('data/signals.npy',np.array(X))
