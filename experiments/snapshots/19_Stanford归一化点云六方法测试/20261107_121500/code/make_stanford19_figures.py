# -*- coding: utf-8 -*-
"""Stanford normalized six-model candidate figures."""
import os,csv,json,importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT=r"E:\论文实验\19_Stanford归一化点云六方法测试\20261107_121500"; FIG=os.path.join(ROOT,"figures");os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":7})
spec=importlib.util.spec_from_file_location("P",r"G:\deepseek做多分支点云体积计算\program_v5_closure.py");P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
meta=json.load(open(os.path.join(ROOT,"manifest.json"),encoding="utf-8"))["inputs"]
pal=np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127],[188,189,34],[227,119,194],[140,86,75],[196,156,148],[199,199,199],[31,119,180]],float)/255


def main():
 # A: six rows raw/proposed
 fig=plt.figure(figsize=(10,18))
 for i,e in enumerate(meta):
  pts=P.read_points(e["input_path"]);ids=np.arange(0,len(pts),max(1,len(pts)//25000));p=pts[ids]
  ax=fig.add_subplot(6,2,2*i+1,projection="3d");ax.scatter(p[:,0],p[:,1],p[:,2],s=.25,c="0.45");ax.set_title("%s: raw" % e["name"],fontsize=8);ax.view_init(18,-60);ax.set_box_aspect(np.ptp(p,axis=0));ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
  lab=np.load(os.path.join(ROOT,"results","proposed",e["name"],"labels.npy"))[ids];cols=np.zeros((len(ids),3))
  for j,l in enumerate(sorted(set(lab.tolist()))):cols[lab==l]=pal[j%len(pal)]
  ax=fig.add_subplot(6,2,2*i+2,projection="3d");ax.scatter(p[:,0],p[:,1],p[:,2],s=.25,c=cols);ax.set_title("%s: Proposed" % e["name"],fontsize=8);ax.view_init(18,-60);ax.set_box_aspect(np.ptp(p,axis=0));ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
 fig.suptitle("Stanford normalized clouds: raw points and Proposed segmentation (display subsample)",fontsize=10,y=0.995);fig.tight_layout(rect=[0,0,1,0.985]);fig.savefig(os.path.join(FIG,"figA_raw_vs_proposed.png"),dpi=600);fig.savefig(os.path.join(FIG,"figA_raw_vs_proposed.pdf"));plt.close(fig)
 # B: one actual section band per model, chosen by largest raw point count among interior 60% of layers
 fig=plt.figure(figsize=(12,7))
 for i,e in enumerate(meta):
  fr=json.load(open(os.path.join(ROOT,"results",f"{i+1:02d}_No_decomposition","frame.json"),encoding="utf-8"));rows=list(csv.DictReader(open(os.path.join(ROOT,"results",f"{i+1:02d}_No_decomposition","layers.csv"),encoding="utf-8-sig")));ss=np.array([float(x["s_m"]) for x in rows]);lo,hi=np.quantile(ss,[.2,.8]);cand=[j for j,x in enumerate(rows) if lo<=float(x["s_m"])<=hi];pts=P.read_points(e["input_path"]);A=np.array(fr["pca_axes_columns"]);c=np.array(fr["center"]);v=(pts-c)@A;bands=[int(np.sum(np.abs(v[:,2]-float(rows[j]["s_m"]))<=0.005)) for j in cand];sel=cand[int(np.argmax(bands))];row=rows[sel];s=float(row["s_m"]);band=np.abs(v[:,2]-s)<=0.005;uv=v[band,:2]
  ax=fig.add_subplot(2,3,i+1);ax.scatter(uv[:,0],uv[:,1],s=.4,c="0.35");ax.set_aspect("equal");ax.set_title("%s: s=%.3f, A=%.5f"%(e["name"],s,float(row["area_m2"])),fontsize=8);ax.set_xlabel("u (m)");ax.set_ylabel("v (m)")
 fig.suptitle("Representative section bands (largest valid interior layer; actual points)",fontsize=10);fig.tight_layout();fig.savefig(os.path.join(FIG,"figB_sections.png"),dpi=600);fig.savefig(os.path.join(FIG,"figB_sections.pdf"));plt.close(fig)
 # C: area curves 2x3
 fig,axs=plt.subplots(2,3,figsize=(13,7))
 for i,e in enumerate(meta):
  ax=axs.flat[i]
  for meth,label in [("No_decomposition","No decomposition"),("PCA_2D_convex","PCA + 2D convex hull")]:
   rows=list(csv.DictReader(open(os.path.join(ROOT,"results",f"{i+1:02d}_{meth}","layers.csv"),encoding="utf-8-sig")));s=np.array([float(x["s_m"]) for x in rows]);a=np.array([float(x["area_m2"]) for x in rows]);ax.plot(s,a,lw=1,label=label)
  ax.set_title(e["name"],fontsize=8);ax.set_xlabel("s (m)");ax.set_ylabel("area (m$^2$)");ax.grid(alpha=.2)
 axs.flat[0].legend(fontsize=6);fig.suptitle("Cross-section area along global PCA axis",fontsize=10);fig.tight_layout();fig.savefig(os.path.join(FIG,"figC_area_curves.png"),dpi=600);fig.savefig(os.path.join(FIG,"figC_area_curves.pdf"));plt.close(fig)
 print("figures written")

if __name__=="__main__":main()
