import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
r=pd.read_csv('corrected/results/noise_contrasts.csv')
q=r[r.continuous>0]
f,axes=plt.subplots(1,2,figsize=(8,3.25),layout='constrained',sharey=True)
for j,(name,ax) in enumerate(zip(['moment','score'],axes)):
 ax.axvline(0,ymax=.86,color='#697582',ls='--',lw=1)
 for i,(g,c) in enumerate([('pds','Closed'),('pds','Open'),('test','Closed'),('test','Open')]):
  v=q[(q.group==g)&(q.vision==c)&(q.endpoint==name)]
  for k,t in enumerate(v.itertuples()):
   ax.errorbar(t.diff,i+.12-.24*k,xerr=[[t.diff-t.adjlo],[t.adjhi-t.diff]],color=['#24659d','#ac4a25'][k],fmt=['o','s'][k],ms=4,capsize=2,label=['Gaussian I','Mixture I'][k] if i==0 else None)
 ax.set_yticks(range(4),['PDS, closed','PDS, open','HBEDB, closed','HBEDB, open'])
 ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
 ax.set_xlabel('Energy score difference (mixture C − I)',fontsize=9)
 ax.set_title(['a   Short-increment fourth moment','b   Five-feature score'][j],loc='left',fontsize=10,fontweight='bold')
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(labelsize=8)
 ax.set_ylim(-.45,4.1);ax.legend(ncols=2,fontsize=8,frameon=False,loc='upper center')
for ext in ['svg','png']:f.savefig('figures/Fig7.'+ext,dpi=330)
f.savefig('results/preview7.png',dpi=110)
