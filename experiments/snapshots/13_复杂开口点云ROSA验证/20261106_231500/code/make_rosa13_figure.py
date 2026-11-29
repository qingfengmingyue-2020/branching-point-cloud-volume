# -*- coding: utf-8 -*-
"""ROSA five-config and skeleton overlay figures."""
import os,csv,json
import numpy as np
import open3d as o3d
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT=r"E:\论文实验\13_复杂开口点云ROSA验证\20261106_231500"
PREV=r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
FIG=os.path.join(ROOT,"figures"); os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":7})
MODELS=["Five-branch biomorphic model","Curved trunk with six side branches"]
METHODS=[("proposed_thickness","Proposed"),("no_segmentation","No decomposition"),("rosa","ROSA-guided"),("lbc","LBC-guided"),("lccp","LCCP")]


def load(method,model,i):
 if method=="proposed_thickness": return o3d.io.read_point_cloud(os.path.join(r"E:\论文实验\11_复杂分支开口点云六方法对比\20261106_222500","results",f"{i+1:02d}_Full_pipeline","彩色分割总览.pcd"))
 if method=="no_segmentation":
  rows=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig"))); p=o3d.io.read_point_cloud(rows[i]["input_path"]);p.paint_uniform_color([0.55,0.55,0.55]);return p
 if method=="rosa": return o3d.io.read_point_cloud(os.path.join(ROOT,"segmentations","rosa",model,"segmentation_overview.pcd"))
 return o3d.io.read_point_cloud(os.path.join(PREV,"segmentations",method,model,"segmentation_overview.pcd"))


def main():
 fig=plt.figure(figsize=(13,6.6))
 for ri,model in enumerate(MODELS):
  for ci,(method,label) in enumerate(METHODS):
   ax=fig.add_subplot(2,5,ri*5+ci+1,projection="3d"); p=load(method,model,ri)
   pts=np.asarray(p.points); cols=np.asarray(p.colors); ids=np.arange(0,len(pts),max(1,len(pts)//18000)); pts=pts[ids];cols=cols[ids]
   ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=0.28,c=cols,depthshade=False)
   ax.set_title("%s / %s"%(model,label),fontsize=7)
   ax.set_xlabel("x / m",fontsize=6);ax.set_ylabel("y / m",fontsize=6);ax.set_zlabel("z / m",fontsize=6)
   ax.tick_params(labelsize=5,pad=0);ax.set_yticks([]);ax.set_zticks([])
   try:ax.set_box_aspect((np.ptp(pts[:,0]),np.ptp(pts[:,1]),np.ptp(pts[:,2])))
   except Exception:pass
   ax.view_init(elev=18,azim=-60)
 fig.suptitle("Complex terminal-open models: Proposed / No decomposition / ROSA / LBC / LCCP (display subsample)",fontsize=9)
 fig.subplots_adjust(left=0.03,right=0.98,bottom=0.03,top=0.91,wspace=0.04,hspace=0.22)
 fig.savefig(os.path.join(FIG,"fig_rosa13_comparison.png"),dpi=600);fig.savefig(os.path.join(FIG,"fig_rosa13_comparison.pdf"));plt.close(fig)
 # skeleton overlays
 fig=plt.figure(figsize=(11,4.6))
 for i,model in enumerate(MODELS):
  ax=fig.add_subplot(1,2,i+1,projection="3d"); rows=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig"))); pts=np.asarray(o3d.io.read_point_cloud(rows[i]["input_path"]).points)
  ids=np.arange(0,len(pts),max(1,len(pts)//25000)); ax.scatter(pts[ids,0],pts[ids,1],pts[ids,2],s=0.3,c="0.65",depthshade=False)
  V=[];E=[]
  for line in open(os.path.join("D:\\open13_rosa","case%02d.skeleton.cg"%i),encoding="ascii",errors="replace"):
   s=line.strip()
   if s.startswith("v "): V.append([float(x) for x in s.split()[1:4]])
   elif s.startswith("e "): E.append((int(s.split()[1])-1,int(s.split()[2])-1))
  V=np.array(V)
  for a,b in E:
   ax.plot([V[a,0],V[b,0]],[V[a,1],V[b,1]],[V[a,2],V[b,2]],color="red",lw=1.1)
  ax.set_title("%s / ROSA skeleton"%model,fontsize=8);ax.set_xlabel("x / m",fontsize=6);ax.set_ylabel("y / m",fontsize=6);ax.set_zlabel("z / m",fontsize=6)
  ax.tick_params(labelsize=5,pad=0);ax.set_yticks([]);ax.set_zticks([])
  try:ax.set_box_aspect((np.ptp(pts[ids,0]),np.ptp(pts[ids,1]),np.ptp(pts[ids,2])))
  except Exception:pass
  ax.view_init(elev=18,azim=-60)
 fig.suptitle("ROSA skeleton overlays (display subsample; full geometry)",fontsize=9)
 fig.subplots_adjust(left=0.04,right=0.98,bottom=0.03,top=0.88,wspace=0.02)
 fig.savefig(os.path.join(FIG,"fig_rosa13_skeleton.png"),dpi=600);fig.savefig(os.path.join(FIG,"fig_rosa13_skeleton.pdf"));plt.close(fig)
 print("figures done")


if __name__=="__main__": main()
