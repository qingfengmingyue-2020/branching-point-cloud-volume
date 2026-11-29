# -*- coding: utf-8 -*-
"""Animal comparison and LBC skeleton/junction figures (English, 600 dpi, embedded PDF)."""
import os, csv, json, pickle
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
OLD = r"E:\论文实验\08_动物模型六方法对比\20261106_170203"
FIG = os.path.join(EXP, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"ps.fonttype":42,"font.size":7})
METHODS = [("proposed_thickness","Proposed"),("rosa","ROSA"),("lbc","LBC"),("lccp","LCCP")]
MODELS = ["Goose","Rooster","Cow","Elephant","Deer","Octopus"]


def old_full_path(model):
    m=json.load(open(os.path.join(OLD,"manifest.json"),encoding="utf-8"))
    i=next(i for i,x in enumerate(m["inputs"]) if x["english"]==model)
    return os.path.join(OLD,"results","%02d_Full_pipeline"%(i+1),"彩色分割总览.pcd")


def load_display(model,method):
    if method=="proposed_thickness": path=old_full_path(model)
    else: path=os.path.join(EXP,"segmentations",method,model,"segmentation_overview.pcd")
    if not os.path.exists(path): return None
    p=o3d.io.read_point_cloud(path); pts=np.asarray(p.points); cols=np.asarray(p.colors)
    idx=np.arange(0,len(pts),max(1,len(pts)//25000))
    return pts[idx],cols[idx]


def style3d(ax,pts):
    ax.set_xlabel("x / m",fontsize=6); ax.set_ylabel("y / m",fontsize=6); ax.set_zlabel("z / m",fontsize=6)
    ax.tick_params(labelsize=5,pad=0); ax.set_yticks([]); ax.set_zticks([])
    try: ax.set_box_aspect((np.ptp(pts[:,0]),np.ptp(pts[:,1]),np.ptp(pts[:,2])))
    except Exception: pass
    ax.view_init(elev=18,azim=-60)


def main():
    # two 3-model x 4-method segmentation figures
    for fig_i,models in enumerate([MODELS[:3],MODELS[3:]]):
        fig=plt.figure(figsize=(11,8.2))
        for ri,model in enumerate(models):
            for ci,(method,label) in enumerate(METHODS):
                ax=fig.add_subplot(3,4,ri*4+ci+1,projection="3d")
                data=load_display(model,method)
                if data is None:
                    ax.text2D(0.5,0.5,"ROSA failed\n(recenter dimension mismatch)",ha="center",va="center",transform=ax.transAxes,fontsize=7)
                    ax.set_title("%s / %s"%(model,label),fontsize=7); ax.set_axis_off(); continue
                pts,cols=data
                ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=0.25,c=cols,depthshade=False)
                ax.set_title("%s / %s"%(model,label),fontsize=7)
                style3d(ax,pts)
        fig.suptitle("Animal segmentation comparison (display subsample; independent equal-axis view per panel)",fontsize=10)
        fig.subplots_adjust(left=0.03,right=0.98,bottom=0.03,top=0.92,wspace=0.05,hspace=0.25)
        fig.savefig(os.path.join(FIG,"fig_animal_segmentation_%d.png"%(fig_i+1)),dpi=600)
        fig.savefig(os.path.join(FIG,"fig_animal_segmentation_%d.pdf"%(fig_i+1))); plt.close(fig)
    # six whole-model LBC skeleton overlays (no cropping / no hidden branches)
    fig=plt.figure(figsize=(11,6.0))
    for i,model in enumerate(MODELS):
        ax=fig.add_subplot(2,3,i+1,projection="3d")
        base=os.path.join(EXP,"segmentations","lbc",model)
        p=o3d.io.read_point_cloud(os.path.join(base,"segmentation_overview.pcd"))
        pts=np.asarray(p.points); cols=np.asarray(p.colors)
        G=pickle.load(open(os.path.join(base,"topology_graph.gpickle"),"rb"))
        stride=max(1,len(pts)//25000); idx=np.arange(0,len(pts),stride)
        ax.scatter(pts[idx,0],pts[idx,1],pts[idx,2],s=0.25,c=cols[idx],depthshade=False)
        for a,b in G.edges:
            pa=np.asarray(G.nodes[a]["pos"],float); pb=np.asarray(G.nodes[b]["pos"],float)
            ax.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]],color="black",lw=1.0)
        ax.set_title("%s; LBC graph %d nodes / %d edges"%(model,G.number_of_nodes(),G.number_of_edges()),fontsize=7)
        style3d(ax,pts[idx])
    fig.suptitle("LBC skeleton overlay, all six animals (whole model; display subsample)",fontsize=10)
    fig.subplots_adjust(left=0.02,right=0.98,bottom=0.03,top=0.92,wspace=0.02,hspace=0.16)
    fig.savefig(os.path.join(FIG,"fig_animal_lbc_skeletons.png"),dpi=600)
    fig.savefig(os.path.join(FIG,"fig_animal_lbc_skeletons.pdf")); plt.close(fig)
    print("figures written",FIG)


if __name__=="__main__": main()
