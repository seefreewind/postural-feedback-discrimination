#include <random>
#include <cmath>
#include <vector>
#include <algorithm>
// SI. params Kp Bp Ka Ba tau sigma slope opponentKa opponentBa mode initialTheta noiseTime bodyHeight
// mode 0 normal,1 always-on,2 radial dead-zone,3 smooth C,4 two-link perturbation
extern "C" void simulate(double* p,int isI,int n100,int sub,int fine,unsigned long long seed,double* y,double* stats){
 const double kp=p[0],bp=p[1],ki=p[2],bi=p[3],sd=p[5],a=p[6],kc=p[7],bc=p[8],h=p[12],J=60*h*h,g=588.6*h;
 const double dt=.01/sub,scale=sd*sqrt(dt/fine);
 const int lag=std::lround(p[4]/dt),size=lag+1;
 std::vector<double> th(size,p[10]),vel(size,0.);
 std::mt19937_64 rng(seed);std::normal_distribution<double> norm;
 double x=p[10],v=0.,ou=0.,alpha=p[11]>0?exp(-dt/p[11]):0.,qsd=sd*sqrt((1-alpha*alpha)/(2*std::max(p[11],1e-10)));
 int head=0,prev=0;
 for(int k=0;k<n100;k++){
  double pos=0.,v0=v,torque=0.;
  for(int j=0;j<sub;j++){
   const int tail=(head+1)%size;
   double z=th[tail],w=vel[tail];
   bool on=(p[9]==1 || (p[9]==2?z*z+.04*w*w>a*a:z*(w-a*z)>0));
   double all=ki*z+bi*w, qi=on?all:0.,qc=kc*z+bc*w;
   if(p[9]==3)qc*=1+.4*tanh(z*z/.000025);
   double d=qc-qi,noise=0.;
   for(int u=0;u<fine;u++)noise+=scale*norm(rng);
   if(p[11]>0){ou=ou*alpha+qsd*noise/(sd*sqrt(dt));noise=dt*ou;}
   double resist=kp*x+bp*v+(isI?qi:qc),sx=sin(x);
   double nv=v+((g*sx-resist)*dt+noise)/J;
   pos+=sx;torque+=resist-noise/dt;
   stats[0]+=!on; stats[1]+=all*all; stats[2]+=on?0:all*all;
   stats[3]+=z*z;stats[4]+=z*w;stats[5]+=w*w;
   stats[6]+=qi*z;stats[7]+=qi*w;stats[8]+=qi*qi;
   stats[9]+=d*d;
   if(sd>0 && p[11]==0){
    double predI=v+dt*(g*sx-kp*x-bp*v-qi)/J,predC=v+dt*(g*sx-kp*x-bp*v-qc)/J;
    stats[10]+=((nv-predC)*(nv-predC)-(nv-predI)*(nv-predI))*J*J/(2*sd*sd*dt);
   }
   stats[11]+=on!=prev;prev=on;
   x+=v*dt;v=nv;head=tail;th[head]=x;vel[head]=v;
   stats[12]=std::max(stats[12],std::abs(x));
   if(std::abs(x)>.25 || !std::isfinite(x)){stats[13]=k+.01;return;}
  }
  y[4*k]=100*(h*pos/sub-J*(v-v0)*100/588.6);
  y[4*k+1]=60*h*(v-v0)*100;
  y[4*k+2]=x;y[4*k+3]=v;
  stats[14]=std::max(stats[14],std::abs(y[4*k]-100*torque/sub/588.6));
 }
 for(int i=0;i<10;i++)stats[i]/=n100*sub;
}
