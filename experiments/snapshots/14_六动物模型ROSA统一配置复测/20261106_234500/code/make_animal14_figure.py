# -*- coding: utf-8 -*-
"""Six closed animals ROSA preview: success segmentation+skeleton, failure noted."""
import os,csv,json,numpy as np,open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT=r"E:\论文实验\14_六动物模型ROSA统一配置复测\20261106_234500"; SRC=r"D:\animal14_rosa"
FIG=os.path.join(ROOT,"figures"); os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":7})
MODELS=["Goose","Rooster","Cow","Elephant","Deer","Octopus"]


def graph(i):
 V=[];E=[]
 p=os.path.join(SRC,"animal%02d.skeleton.cg"%i)
 if not os.path.exists(p):return None,None
 for line in open(p,encoding="ascii",errors="replace"):
  s=line.strip()
  if s.startswith("v "):V.append([float(x) for x in s.split()[1:4]])
  elif s.startswith("e "):E.append((int(s.split()[1])-1,int(s.split()[2])-1))
 return np.array(V),E


def main():
 fig=plt.figure(figsize=(12,6.8))
 for i,model in enumerate(MODELS):
  ax=fig.add_subplot(2,3,i+1,projection="3d")
  p=os.path.join(ROOT,"segmentations","rosa",model,"segmentation_overview.pcd")
  if not os.path.exists(p):
   ax.text2D(0.5,0.5,"ROSA failed at recenter\n(empty projection; no volume)",ha="center",va="center",transform=ax.transAxes,fontsize=8)
   ax.set_title(model,fontsize=8);ax.set_axis_off();continue
  pc=o3d.io.read_point_cloud(p);pts=np.asarray(pc.points);cols=np.asarray(pc.colors);idx=np.arange(0,len(pts),max(1,len(pts)//22000));pts=pts[idx];cols=cols[idx]
  ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=0.28,c=cols,depthshade=False)
  V,E=graph(i)
  if V is not None:
   for a,b in E:ax.plot([V[a,0],V[b,0]],[V[a,1],V[b,1]],[V[a,2],V[b,2]],color="black",lw=0.9)
  ax.set_title("%s; ROSA %s"%(model,"ok"),fontsize=8)
  ax.set_xlabel("x / m",fontsize=6);ax.set_ylabel("y / m",fontsize=6);ax.set_zlabel("z / m",fontsize=6)
  ax.tick_params(labelsize=5,pad=0);ax.set_yticks([]);ax.set_zticks([])
  try:ax.set_box_aspect((np.ptp(pts[:,0]),np.ptp(pts[:,1]),np.ptp(pts[:,2])))
  except Exception:pass
  ax.view_init(elev=18,azim=-60)
 fig.suptitle("Closed animal models: ROSA segmentation and skeleton overlay (display subsample; failed cases shown)",fontsize=9)
 fig.subplots_adjust(left=0.03,right=0.98,bottom=0.03,top=0.91,wspace=0.04,hspace=0.22)
 fig.savefig(os.path.join(FIG,"fig_animal14_rosa.png"),dpi=600);fig.savefig(os.path.join(FIG,"fig_animal14_rosa.pdf"));plt.close(fig)
 print("figure written")


if __name__=="__main__": main()
