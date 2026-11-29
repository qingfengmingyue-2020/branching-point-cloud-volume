# -*- coding: utf-8 -*-
"""Generate paired Gaussian coordinate noise clouds for four 1x inputs."""
import os,csv,json,hashlib,numpy as np
from scipy.spatial import cKDTree

ROOT=r"E:\论文实验\25_噪声敏感性实验\20261108_111500"; SRC=r"E:\论文实验\24_尺度敏感性实验\20261108_103000"
CASES=['Y_closed','Y_open','Tree_closed','Tree_open'];SEEDS=[101,202,303];SIG={'mild':0.25,'strong':0.50}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def read(p):
 with open(p,'rb') as f:
  hdr={}
  while True:
   l=f.readline();s=l.decode('ascii','replace').strip()
   if not s or s.startswith('#'):continue
   a=s.split();hdr[a[0].upper()]=a[1:]
   if a[0].upper()=='DATA':off=f.tell();break
 n=int(hdr['POINTS'][0]);a=np.fromfile(p,dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]),offset=off,count=n);return np.column_stack([a['x'],a['y'],a['z']]).astype(float),a['rgb'].astype(np.uint32)

def write(P,C,p):
 n=len(P);dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]);a=np.empty(n,dt);a['x']=P[:,0];a['y']=P[:,1];a['z']=P[:,2];a['rgb']=C
 with open(p,'wb') as f:
  f.write(("VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n"%(n,n)).encode('ascii'));f.write(a.tobytes())

def main():
 srcrows=list(csv.DictReader(open(os.path.join(SRC,'input_manifest.csv'),encoding='utf-8-sig')));base=[]
 for x in srcrows:
  if x['input_id'] in CASES and float(x['scale_s'])==1.0:base.append(x)
 meta=[];inrows=[]
 dnnmap={}
 for x in base:
  if x['variant']=='closed':
   P,C=read(x['pcd_path']);dnn=float(np.median(cKDTree(P).query(P,k=2,workers=-1)[0][:,1]));dnnmap[x['geometry']]=dnn
 for x in base:
  P,C=read(x['pcd_path']);dnn=dnnmap[x['geometry']]
  inrows.append({'input_id':x['input_id'],'geometry':x['geometry'],'variant':x['variant'],'point_count':len(P),'pcd_path':x['pcd_path'],'pcd_sha256':x['pcd_sha256'],'reference_volume_m3':x['reference_volume_m3'],'dNN_m':dnn})
  for seed in SEEDS:
   rng=np.random.default_rng(seed);Z=rng.standard_normal((len(P),3))
   for level in ['mild','strong']:
    sig=SIG[level]*dnn;Pp=P+sig*Z;out=os.path.join(ROOT,'pcd',f'{x["input_id"]}_{level}_seed{seed}.pcd');write(Pp,C,out);rb,cb=read(out);delta=rb-P;meta.append({'input_id':x['input_id'],'geometry':x['geometry'],'variant':x['variant'],'level':level,'seed':seed,'sigma_mm':sig*1000,'sigma_m':sig,'dNN_m':dnn,'point_count':len(P),'pcd_path':out,'pcd_sha256':sha(out),'mean_dx_m':float(delta[:,0].mean()),'mean_dy_m':float(delta[:,1].mean()),'mean_dz_m':float(delta[:,2].mean()),'std_dx_m':float(delta[:,0].std()),'std_dy_m':float(delta[:,1].std()),'std_dz_m':float(delta[:,2].std()),'readback_ok':bool(np.allclose(rb,Pp.astype(np.float32),atol=1e-6) and np.array_equal(cb,C))})
  print(x['input_id'],'dNN',dnn,'generated',flush=True)
 with open(os.path.join(ROOT,'input_manifest.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(inrows[0]));w.writeheader();w.writerows(inrows)
 with open(os.path.join(ROOT,'noise_manifest.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(meta[0]));w.writeheader();w.writerows(meta)

if __name__=='__main__':main()
