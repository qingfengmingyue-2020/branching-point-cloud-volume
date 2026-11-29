# -*- coding: utf-8 -*-
"""Generate s=0.5,1,2 clouds for Y/Tree closed/open; preserve point order and RGB."""
import os,csv,json,hashlib,shutil,numpy as np

ROOT=r"E:\论文实验\24_尺度敏感性实验\20261108_103000"
C=r"E:\论文实验\分支闭合点云"; O=r"E:\论文实验\分支开口点云"
CASES=[
('Y_closed','01_Y形_零壁厚_闭合',os.path.join(C,'01_Y形_零壁厚_闭合.pcd'),0.5066698666597437),
('Y_open','01_Y形_零壁厚_全部末端开口',os.path.join(O,'01_Y形_零壁厚_全部末端开口.pcd'),0.5066698666597437),
('Tree_closed','03_树状_零壁厚_闭合',os.path.join(C,'03_树状_零壁厚_闭合.pcd'),0.4589252712912975),
('Tree_open','03_树状_零壁厚_全部末端开口',os.path.join(O,'03_树状_零壁厚_全部末端开口.pcd'),0.4589252712912975)]
SCALES=[0.5,1.0,2.0]

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def read_pcd(p):
 with open(p,'rb') as f:
  hdr={}
  while True:
   l=f.readline();s=l.decode('ascii','replace').strip()
   if not s or s.startswith('#'):continue
   a=s.split();hdr[a[0].upper()]=a[1:]
   if a[0].upper()=='DATA':off=f.tell();break
 n=int(hdr['POINTS'][0]);arr=np.fromfile(p,dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]),offset=off,count=n);return np.column_stack([arr['x'],arr['y'],arr['z']]).astype(float),arr['rgb'].astype(np.uint32)

def write_pcd(P,rgb,path):
 n=len(P);dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]);a=np.empty(n,dt);a['x']=P[:,0];a['y']=P[:,1];a['z']=P[:,2];a['rgb']=rgb
 with open(path,'wb') as f:
  f.write(("VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n"%(n,n)).encode('ascii'));f.write(a.tobytes())

def main():
 centers={}
 for tag,src,path,ref in CASES:
  P,rgb=read_pcd(path);lo=P.min(0);hi=P.max(0);c=(lo+hi)/2;centers[tag]=c
 # shared center per geometry from closed
 meta=[]
 for tag,src,path,ref in CASES:
  geom=tag.split('_')[0];c=centers[geom+'_closed'];P,rgb=read_pcd(path)
  for s in SCALES:
   Pp=P if s==1.0 else c+s*(P-c)
   out=os.path.join(ROOT,'pcd',f'{tag}_s{s:.1f}.pcd');write_pcd(Pp,rgb,out)
   rb,rgb2=read_pcd(out);ok=np.allclose(rb,Pp.astype(np.float32),atol=1e-6) and len(rb)==len(P) and np.array_equal(rgb2,rgb)
   meta.append({'input_id':tag,'geometry':geom,'variant':'closed' if 'closed' in tag else 'open','source_pcd':path,'source_sha256':sha(path),'scale_s':s,'scale_center_m':c.tolist(),'point_count':len(P),'reference_volume_m3':ref*(s**3),'pcd_path':out,'pcd_sha256':sha(out),'readback_ok':bool(ok),'bbox_min_m':Pp.min(0).tolist(),'bbox_max_m':Pp.max(0).tolist(),'color_unique':int(len(np.unique(rgb2)))})
   print(tag,s,len(P),ok,out,flush=True)
 with open(os.path.join(ROOT,'input_manifest.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(meta[0]));w.writeheader();w.writerows(meta)

if __name__=='__main__':main()
