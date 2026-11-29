# -*- coding: utf-8 -*-
"""Export ROSA labels for the animal cases that completed."""
import os, csv, json
import numpy as np
import open3d as o3d
import networkx as nx
from animal_common import export, labels_from_graph

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
WORK = r"D:\animal10_work\rosa_inputs"


def read_cg(path):
    V=[]; E=[]
    for line in open(path,encoding="ascii",errors="replace"):
        s=line.strip()
        if not s or s.startswith("#"): continue
        p=s.split()
        if p[0]=="v": V.append([float(p[1]),float(p[2]),float(p[3])])
        elif p[0]=="e": E.append((int(p[1])-1,int(p[2])-1))
    G=nx.Graph(); G.add_nodes_from(range(len(V))); G.add_edges_from(E)
    for i,p in enumerate(V): G.nodes[i]["pos"]=np.asarray(p,float)
    return G


def main():
    rows=list(csv.DictReader(open(os.path.join(EXP,"input_manifest.csv"),encoding="utf-8-sig")))
    out=[]
    for i,r in enumerate(rows):
        cg=os.path.join(WORK,"animal%02d.skeleton.cg"%i); sm=os.path.join(WORK,"animal%02d.summary.txt"%i)
        if not (os.path.exists(cg) and os.path.exists(sm)):
            out.append({"english":r["english"],"status":"failed_recenter","error":"no .cg/summary","volume":"","err":"","parts":"","seg":"","vol_s":"","core":"","result_path":""}); continue
        G=read_cg(cg); full=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(float)
        labels,paths,pos=labels_from_graph(full,G,sample_step=0.01)
        summary={}
        for line in open(sm,encoding="ascii"):
            if "=" in line: k,v=line.strip().split("=",1); summary[k]=v
        seg=float(summary["seconds"])
        det,rp=export("rosa",r,full,labels,seg,G,extra={"rosa_nodes":G.number_of_nodes(),"rosa_edges":G.number_of_edges(),"rosa_branches":len(paths),
            "rosa_points":int(summary["points"]),"rosa_seconds":seg,"downsample_cap":"1500 points, 0.06 m voxel","time_scope":"MATLAB internal tic/toc; includes NOFF read and all ROSA stages; excludes MATLAB process startup"})
        base=os.path.join(EXP,"segmentations","rosa",r["english"]); os.makedirs(base,exist_ok=True)
        with open(os.path.join(base,"nodes.csv"),"w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["node","x","y","z","degree"])
            for n in G.nodes:
                p=pos[n]; w.writerow([int(n),p[0],p[1],p[2],G.degree(n)])
        with open(os.path.join(base,"edges.csv"),"w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["u","v"])
            for a,b in G.edges: w.writerow([int(a),int(b)])
        import shutil; shutil.copy2(cg,os.path.join(base,"skeleton.cg")); shutil.copy2(sm,os.path.join(base,"summary.txt"))
        out.append({"english":r["english"],"status":"ok","error":"","volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":seg,"vol_s":det["volume_seconds"],"core":det["core_seconds"],"result_path":rp})
        print(r["english"],det["parts"],det["signed_relative_error_pct"],flush=True)
    with open(os.path.join(EXP,"rosa_animal_run_results.csv"),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__=="__main__": main()
