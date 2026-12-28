from model import *
p=ref()
for i in (0,1):
 p[10]=.01;p[5]=0
 y,s=run(p,i,123)
 print('Asai deterministic',i,margin(p),s[12:],'tail',np.max(abs(y[-1000:,2])))
 assert s[13]==0 and np.max(abs(y[-1000:,2]))<.001 and s[14]<1e-8
p=ref();p[9]=1;p[2:4]=p[7:9]
for i in (0,1):
 y,s=run(p,i,123)
 assert s[10]==0 and s[13]==0
print('null exact')
p[2:4]=[410,230]
assert margin(p)>0
for i in (0,1):
 a=np.stack([run(p,i,1000+i*500+k,T=12)[1] for k in range(400)])
 assert not a[:,13].any()
 kl=a[:,9]*12/(2*p[5]**2)
 ll=a[:,10]*(2*i-1)
 print(i,'KL LL mean, diff SE',kl.mean(),ll.mean(),(ll-kl).std()/20)
 assert ll.mean()>0 and abs((ll-kl).mean())<4*(ll-kl).std()/20
