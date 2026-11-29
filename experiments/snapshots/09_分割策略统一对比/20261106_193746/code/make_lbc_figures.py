# -*- coding: utf-8 -*-
"""LBC overview and junction figures (English, Times New Roman, 600 dpi PNG + embedded PDF)."""
import os, csv, json, pickle
import numpy as np
import open3d as o3d
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
FIG = os.path.join(EXP, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":8})
PAL = np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127]], dtype=float)/255.0
FAMILIES = ["01_Y形_零壁厚_闭合","02_十字交叉型_零壁厚_闭合","03_树状_零壁厚_闭合","04_主根型_零壁厚_闭合"]
FAM_EN = ["Y-shaped", "Cross", "Tree", "Root"]


def load_case(model):
    base=os.path.join(EXP,"segmentations","lbc",model)
    pcd=o3d.io.read_point_cloud(os.path.join(("E:\\论文实验\\分支闭合点云" if "闭合" in model else "E:\\论文实验\\分支开口点云"),model+".pcd"))
    pts=np.asarray(pcd.points); lab=np.load(os.path.join(base,"labels.npy"))
    G=pickle.load(open(os.path.join(base,"topology_graph.gpickle"),"rb"))
    segs=[]
    for a,b in G.edges:
        segs.append((np.asarray(G.nodes[a]["pos"]),np.asarray(G.nodes[b]["pos"])))
    return pts,lab,G,segs


def draw(ax,pts,lab,segs,title,stride=20,center=None,radius=None,view=None):
    ids=np.arange(0,len(pts),stride)
    if center is not None:
        m=np.linalg.norm(pts-center,axis=1)<=radius; ids=np.flatnonzero(m)[::max(1,stride//2)]
    cols=np.zeros((len(ids),3))
    for i,l in enumerate(np.unique(lab[ids])): cols[lab[ids]==l]=PAL[int(l)%len(PAL)]
    ax.scatter(pts[ids,0],pts[ids,1],pts[ids,2],s=0.35,c=cols,depthshade=False)
    for a,b in segs:
        ax.plot([a[0],b[0]],[a[1],b[1]],[a[2],b[2]],color="black",linewidth=1.2)
    ax.set_title(title,fontsize=8)
    ax.set_xlabel("x / m"); ax.set_ylabel("y / m"); ax.set_zlabel("z / m")
    ax.tick_params(labelsize=6)
    if view is not None: ax.view_init(elev=view[0],azim=view[1])
    # equal aspect
    try:
        ax.set_box_aspect((np.ptp(pts[ids,0]),np.ptp(pts[ids,1]),np.ptp(pts[ids,2])))
    except Exception: pass


def main():
    cases = list(FAMILIES) + [fam.replace("闭合", "全部末端开口") for fam in FAMILIES]
    fig=plt.figure(figsize=(13,7.2))
    for i,model in enumerate(cases):
        ax=fig.add_subplot(2,4,i+1,projection="3d")
        pts,lab,G,segs=load_case(model)
        draw(ax,pts,lab,segs,"%s, %s" % (FAM_EN[i % 4], "closed" if "闭合" in model else "open"),stride=22,view=(20,-60))
    fig.suptitle("LBC skeleton-guided segmentation overview (display subsample; equal axes)",fontsize=10)
    fig.subplots_adjust(left=0.04,right=0.97,bottom=0.04,top=0.90,wspace=0.10,hspace=0.32); fig.savefig(os.path.join(FIG,"fig_lbc_overview.png"),dpi=600); fig.savefig(os.path.join(FIG,"fig_lbc_overview.pdf")); plt.close(fig)
    fig=plt.figure(figsize=(12,3.2))
    for i,model in enumerate(FAMILIES):
        ax=fig.add_subplot(1,4,i+1,projection="3d")
        pts,lab,G,segs=load_case(model)
        deg=dict(G.degree()); j=max(deg,key=deg.get); center=np.asarray(G.nodes[j]["pos"])
        draw(ax,pts,lab,segs,"%s\njunction degree %d"%(FAM_EN[i],deg[j]),stride=10,center=center,radius=0.45,view=(18,-60))
    fig.suptitle("LBC junction close-ups, closed cases (all four families)",fontsize=10)
    fig.tight_layout(rect=[0,0,1,0.92]); fig.savefig(os.path.join(FIG,"fig_lbc_junctions.png"),dpi=600); fig.savefig(os.path.join(FIG,"fig_lbc_junctions.pdf")); plt.close(fig)
    print("figures written",FIG)


if __name__=="__main__": main()
