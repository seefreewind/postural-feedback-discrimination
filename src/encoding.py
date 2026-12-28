from zipfile import ZipFile
import numpy as np
z=ZipFile('data/hbedb.zip')
a=[]
for f in z.namelist():
 if f.endswith('.dat'):
  x=np.frombuffer(z.read(f),'<i4').reshape(-1,8)
  hi=x==2147483647
  a.append([(x==-2147483648).sum(),hi.sum(),(hi[1:]&hi[:-1]).sum(),(hi[2:]&hi[1:-1]&hi[:-2]).sum(),hi.any(0).sum()])
a=np.array(a)
print('min, max, sum for sentinel / max / pair / triple / channels')
print(a.min(0),a.max(0),a.sum(0))
assert a[:,0].sum()==0 and a[:,3].sum()==0
