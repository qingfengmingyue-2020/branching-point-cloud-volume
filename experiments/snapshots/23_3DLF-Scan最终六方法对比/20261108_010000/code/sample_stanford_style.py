# -*- coding: utf-8 -*-
"""Final 3DLF sampling: exact Stanford-style area candidates + 3 mm voxel dedupe."""
import os,csv,json,hashlib,math,shutil,collections
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree

ROOT=r"E:\论文实验\23_3DLF-Scan最终六方法对比\20261108_010000"
SRC=r"E:\实测点云\3DLF-Scan 打印模型扫描数据集\用于测试"
CAPROOT=r"E:\论文实验\22_3DLF-Scan同尺度复测\20261108_001500"
TMP=r"D:\threeDLF23";os.makedirs(TMP,exist_ok=True)
H=0.003;MULT=32
FILES=[('bunny','bunny_去圆盘.ply','bunny_去圆盘_capped_scaled.ply',2026110700),('happy','happy_去圆盘.ply','happy_去圆盘_capped_scaled.ply',2026110702),('armadillo','armadillo_去圆盘.ply','armadillo_去圆盘_capped_scaled.ply',2026110704),('lucy','lucy_去圆盘.ply','lucy_去圆盘_capped_scaled.ply',2026110705)]

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def read_mesh(src,i):
 p=os.path.join(TMP,'open_%d.ply'%i);shutil.copy2(src,p);return o3d.io.read_triangle_mesh(p)

def write_pcd(P,C,path):
 n=len(P);rgb=(C[:,0].astype(np.uint32)<<16)|(C[:,1].astype(np.uint32)<<8)|C[:,2].astype(np.uint32)
 with open(path,'wb') as f:
  f.write(("VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n"%(n,n)).encode('ascii'))
  a=np.empty(n,dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]));a['x']=P[:,0];a['y']=P[:,1];a['z']=P[:,2];a['rgb']=rgb;f.write(a.tobytes())

def main():
 rows=[]
 for i,(name,fn,capfn,seed) in enumerate(FILES):
  m=read_mesh(SRC+'\\'+fn,i);V=np.asarray(m.vertices);F=np.asarray(m.triangles);C=np.asarray(m.vertex_colors);span=V.max(0)-V.min(0);s=2.0/(span.max()/1000.0);V=V/1000.0*s
  tri=V[F];ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2;area=float(ar.sum());lo=V.min(0);hi=V.max(0);origin=lo-H*.1;dims=np.ceil((hi-origin)/H).astype(np.int64)+2;seen=np.zeros(int(np.prod(dims)),bool);cdf=np.cumsum(ar);budget=int(math.ceil(area/H**2*MULT));rng=np.random.default_rng(seed);PS=[];CS=[]
  print(name,'scale',s,'area',area,'budget',budget,flush=True)
  for st in range(0,budget,400000):
   n=min(400000,budget-st);fi=np.searchsorted(cdf,rng.random(n)*area);t=tri[fi];u=np.sqrt(rng.random(n));w=rng.random(n);b=np.column_stack((1-u,u*(1-w),u*w));xyz=np.einsum('ni,nij->nj',b,t).astype(np.float32)
   ij=np.floor((xyz.astype(float)-origin)/H).astype(np.int64);assert (ij>=0).all() and (ij<dims).all();keys=(ij[:,0]*dims[1]+ij[:,1])*dims[2]+ij[:,2];uniq,idx=np.unique(keys,return_index=True);keep=~seen[uniq];idx=idx[keep];seen[uniq[keep]]=True
   if not len(idx):continue
   # interpolate vertex color
   c0=C[F[fi[idx],0]];c1=C[F[fi[idx],1]];c2=C[F[fi[idx],2]];col=c0+u[idx,None]*(c1-c0)+w[idx,None]*(c2-c0);PS.append(xyz[idx]);CS.append(np.clip(col*255,0,255).astype(np.uint8))
  P=np.concatenate(PS);Cout=np.concatenate(CS);pcd=os.path.join(ROOT,'pcd',name+'.pcd');write_pcd(P,Cout,pcd)
  test=np.random.default_rng(88).choice(len(P),min(10000,len(P)),replace=False);nn=cKDTree(P).query(P[test],k=2,workers=2)[0][:,1]
  cap=os.path.join(CAPROOT,'capped_meshes',capfn)
  rows.append({'model':name,'open_mesh':fn,'open_mesh_sha256':sha(SRC+'\\'+fn),'scale_s':s,'open_bbox_mm':[round(float(x),3) for x in span],'scaled_bbox_m':[round(float(x),3) for x in (P.max(0)-P.min(0))],'surface_area_m2':area,'candidate_multiplier':MULT,'candidate_count':budget,'voxel_m':H,'seed':seed,'point_count':len(P),'nn_p05_m':float(np.quantile(nn,.05)),'nn_p50_m':float(np.quantile(nn,.5)),'nn_p95_m':float(np.quantile(nn,.95)),'pcd_path':pcd,'pcd_sha256':sha(pcd),'capped_mesh':cap,'capped_mesh_sha256':sha(cap)})
  print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
 with open(os.path.join(ROOT,'scale_sampling_manifest.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
