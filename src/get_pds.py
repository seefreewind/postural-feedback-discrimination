from pathlib import Path
import hashlib,re,json,subprocess,concurrent.futures as cf
out=Path('data/pds');out.mkdir(exist_ok=True)
meta=Path('data/figshare.json')
if not meta.exists():subprocess.run(['curl','-fsSL','https://api.figshare.com/v2/articles/4525082','-o',str(meta)],check=True)
files=[v for v in json.loads(meta.read_text())['files'] if re.match(r'PDS\d\d[OC]R[123]grf.txt$',v['name']) or v['name']=='PDSinfo.txt']
assert len(files)==295
def one(v):
 p=out/v['name']
 for url in [None,v['download_url'],'https://figshare.com/ndownloader/files/'+str(v['id']),'https://raw.githubusercontent.com/BMClab/datasets/master/PDS/data/'+p.name]:
  if url:subprocess.run(['curl','-fsSL','--max-time','25',url,'-o',str(p)],stderr=subprocess.DEVNULL)
  if p.exists() and hashlib.md5(p.read_bytes()).hexdigest()==v['computed_md5']:return True
 print('fail',p.name,flush=True);return False
with cf.ThreadPoolExecutor(6) as ex:
 for n,ok in enumerate(ex.map(one,files),1):
  assert ok
  if n%40==0:print(n,flush=True)
print('all verified',n)
