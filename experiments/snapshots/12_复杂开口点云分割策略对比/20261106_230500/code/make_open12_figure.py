# -*- coding: utf-8 -*-
"""Two open models × four segmentation configurations figure."""
import os, json
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT=r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
OLD=r"E:\论文实验\11_复杂分支开口点云六方法对比\20261106_222500"
FIG=os.path.join(ROOT,"figures"); os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":7})
MODELS=["Five-branch biomorphic model","Curved trunk with six side branches"]
METHODS=[("proposed_thickness","Proposed"),("no_segmentation","No decomposition"),("lbc","LBC-guided"),("lccp","LCCP")]


def load(method,model,i):
 if method=="proposed_thickness":
  p=os.path.join(OLD,"results",f"{i+1:02d}_Full_pipeline","彩色分割总览.pcd")
  return o3d.io.read_point_cloud(p)
 if method=="no_segmentation":
  m=json.load(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")) if False else None
  # input pcd from manifest
  import csv
  rows=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
  pcd=o3d.io.read_point_cloud(rows[i]["input_path"]); pcd.paint_uniform_color([0.55,0.55,0.55]); return pcd
 p=os.path.join(ROOT,"segmentations",method,model,"segmentation_overview.pcd")
 return o3d.io.read_point_cloud(p)


def main():
 fig=plt.figure(figsize=(12,6.6))
 for ri,model in enumerate(MODELS):
  for ci,(method,label) in enumerate(METHODS):
   ax=fig.add_subplot(2,4,ri*4+ci+1,projection="3d")
   p=load(method,model,ri); pts=np.asarray(p.points); cols=np.asarray(p.colors)
   idx=np.arange(0,len(pts),max(1,len(pts)//22000)); pts=pts[idx]; cols=cols[idx]
   ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=0.28,c=cols,depthshade=False)
   ax.set_title("%s / %s"%(model,label),fontsize=7)
   ax.set_xlabel("x / m",fontsize=6); ax.set_ylabel("y / m",fontsize=6); ax.set_zlabel("z / m",fontsize=6)
   ax.tick_params(labelsize=5,pad=0); ax.set_yticks([]); ax.set_zticks([])
   try: ax.set_box_aspect((np.ptp(pts[:,0]),np.ptp(pts[:,1]),np.ptp(pts[:,2])))
   except Exception: pass
   ax.view_init(elev=18,azim=-60)
 fig.suptitle("Complex terminal-open models: segmentation configurations (display subsample; independent equal-axis view per panel)",fontsize=9)
 fig.subplots_adjust(left=0.03,right=0.98,bottom=0.03,top=0.91,wspace=0.05,hspace=0.24)
 fig.savefig(os.path.join(FIG,"fig_open12_segmentation.png"),dpi=600)
 fig.savefig(os.path.join(FIG,"fig_open12_segmentation.pdf")); plt.close(fig)
 print("figure written")

if __name__=="__main__": main()
