# -*- coding: utf-8 -*-
"""3DLF resampled cloud, Proposed segmentation, and bottom-opening view."""
import os,json,csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT=r"E:\论文实验\23_3DLF-Scan最终六方法对比\20261108_010000"; FIG=os.path.join(ROOT,"figures");os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":8})
man=json.load(open(os.path.join(ROOT,"manifest.json"),encoding="utf-8"))["inputs"]
pal=np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127],[188,189,34],[227,119,194],[140,86,75],[196,156,148],[199,199,199],[31,119,180]],float)/255


def read_pcd(path):
 with open(path,'rb') as f:
  hdr={}
  while True:
   l=f.readline();s=l.decode('ascii','replace').strip()
   if not s or s.startswith('#'):continue
   a=s.split();hdr[a[0].upper()]=a[1:]
   if a[0].upper()=='DATA':off=f.tell();break
 n=int(hdr['POINTS'][0]);arr=np.fromfile(path,dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]),offset=off,count=n)
 pts=np.column_stack([arr['x'],arr['y'],arr['z']]).astype(float);rgb=arr['rgb'];cols=np.column_stack([(rgb>>16)&255,(rgb>>8)&255,rgb&255]).astype(float)/255
 return pts,cols


def main():
 fig=plt.figure(figsize=(11,13))
 for i,m in enumerate(man):
  pts,col=read_pcd(m['path']);lab=np.load(os.path.join(ROOT,'results','proposed',m['name'],'labels.npy'));ids=np.arange(0,len(pts),max(1,len(pts)//30000));p=pts[ids]
  ax=fig.add_subplot(4,3,i*3+1,projection='3d');ax.scatter(p[:,0],p[:,1],p[:,2],s=.3,c=col[ids]);ax.set_title('%s resampled (%d points)'%(m['name'],m['point_count']),fontsize=8);ax.view_init(18,-60);ax.set_box_aspect(np.ptp(p,axis=0));ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
  l=lab[ids];cc=np.zeros((len(ids),3))
  for j,u in enumerate(sorted(set(l.tolist()))):cc[l==u]=pal[j%len(pal)]
  ax=fig.add_subplot(4,3,i*3+2,projection='3d');ax.scatter(p[:,0],p[:,1],p[:,2],s=.3,c=cc);ax.set_title('%s Proposed (parts=%d)'%(m['name'],len(set(lab.tolist()))),fontsize=8);ax.view_init(18,-60);ax.set_box_aspect(np.ptp(p,axis=0));ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
  z=pts[:,2];band=z<=np.quantile(z,.20);q=pts[band];qc=col[band];sel=np.arange(0,len(q),max(1,len(q)//20000));q=q[sel];qc=qc[sel]
  ax=fig.add_subplot(4,3,i*3+3,projection='3d');ax.scatter(q[:,0],q[:,1],q[:,2],s=.45,c=qc);ax.set_title('%s bottom opening (lowest 20%%)'%m['name'],fontsize=8);ax.view_init(-80,-60);ax.set_box_aspect(np.ptp(q,axis=0) if len(q) else (1,1,1));ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
 fig.suptitle('3DLF-Scan resampled clouds: raw color, Proposed parts, and bottom opening (display subsample)',fontsize=10);fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(os.path.join(FIG,'fig_3dlf21_overview.png'),dpi=600);fig.savefig(os.path.join(FIG,'fig_3dlf21_overview.pdf'));plt.close(fig)
 print('done')

if __name__=='__main__':main()
