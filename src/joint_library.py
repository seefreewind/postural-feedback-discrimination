from scan import *
U=qmc.Sobol(8,seed=74538).random_base2(13)
P=[]
for u in U:
 kp=(.4+.6*u[0])*588.6; bp=(.01+.49*u[1])*np.sqrt(60*588.6)
 a=(-bp-np.sqrt(bp*bp+240*(588.6-kp)))/120*(.5+.5*int(3*u[2]))
 ka=(.05+1.95*u[3])*588.6;ba=(.01+1.49*u[4])*np.sqrt(60*588.6)
 P.append([kp,bp,ka,ba,.002*round(40+135*u[5]),.1*20**u[6],a,ka,ba,0,0,.1*12**u[7],1])
P=np.array(P)
for x,y in [(0,7),(1,6)]:
 assert np.all(np.histogram2d(U[:,x],U[:,y],8,range=((0,1),(0,1)))[0]==128)
def task(k):
 g,i=divmod(k,2)
 p=P[g]
 out=np.full((6,13),np.nan)
 if not i and margin(p)<=0:return out
 for j in range(6):
  y,s=run(p,i,6000000+6*k+j,T=75)
  if not s[13]:out[j]=feat(sosfiltfilt(sos,y[1500:,0]))
 return out
with ThreadPoolExecutor(5) as ex:
 A=np.stack(list(ex.map(task,range(2*len(P))))).reshape(len(P),2,6,13)
np.savez('results/ou.npz',P=P,A=A)
print('complete per class',np.isfinite(A).all((2,3)).sum(0))
