# -*- coding: utf-8 -*-
"""Export ROSA labels/volume for two open models using the rule-config downstream."""
import os, csv, json, time, shutil
import numpy as np
import open3d as o3d
import networkx as nx
import animal_common as ac

ROOT=r"E:\论文实验\13_复杂开口点云ROSA验证\20261106_231500"
SRC=r"D:\open13_rosa"
ac.EXP=ROOT


def read_cg(path):
 V=[];E=[]
 for line in open(path,encoding="ascii",errors="replace"):
  s=line.strip()
  if s.startswith("v "):V.append([float(x) for x in s.split()[1:4]])
  elif s.startswith("e "):E.append((int(s.split()[1])-1,int(s.split()[2])-1))
 G=nx.Graph();G.add_nodes_from(range(len(V)));G.add_edges_from(E)
 for i,p in enumerate(V):G.nodes[i]["pos"]=np.asarray(p,float)
 return G


def main():
 rows=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
 out=[]
 for i,r in enumerate(rows):
  name=r["english"]; cg=os.path.join(SRC,"case%02d.skeleton.cg"%i); sm=os.path.join(SRC,"case%02d.summary.txt"%i)
  G=read_cg(cg); pts=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(float)
  st=time.perf_counter(); labels,paths,pos=ac.labels_from_graph(pts,G,sample_step=0.01); mapping_s=time.perf_counter()-st
  summary={}
  for line in open(sm,encoding="ascii"):
   if "=" in line:k,v=line.strip().split("=",1);summary[k]=v
  seg=float(summary["seconds"])+mapping_s
  det,rp=ac.export("rosa",{**r,"reference_volume_m3":float(r["reference_volume_m3"]),"point_count":int(r["point_count"])},pts,labels,seg,G,
                   extra={"rosa_nodes":G.number_of_nodes(),"rosa_edges":G.number_of_edges(),"rosa_branches":len(paths),"rosa_seconds":float(summary["seconds"]),"mapping_seconds":mapping_s,"downsample":"voxel 0.05 m; cap 3500 uniform index; normals radius 0.10 max_nn 30, orient 20","time_scope":"MATLAB internal stages + Python mapping; excludes MATLAB startup and file export"})
  base=os.path.join(ROOT,"segmentations","rosa",name); os.makedirs(base,exist_ok=True)
  with open(os.path.join(base,"nodes.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["node","x","y","z","degree"])
   for n in G.nodes:
    p=pos[n];w.writerow([int(n),p[0],p[1],p[2],G.degree(n)])
  with open(os.path.join(base,"edges.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["u","v"])
   for a,b in G.edges:w.writerow([int(a),int(b)])
  shutil.copy2(cg,os.path.join(base,"skeleton.cg"));shutil.copy2(sm,os.path.join(base,"summary.txt"))
  out.append({"english":name,"volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":seg,"vol_s":det["volume_seconds"],"core":det["core_seconds"],"result_path":rp,"nodes":G.number_of_nodes(),"edges":G.number_of_edges()})
  print(name,"nodes",G.number_of_nodes(),"edges",G.number_of_edges(),"branches",len(paths),"parts",det["parts"],"err",det["signed_relative_error_pct"],flush=True)
 with open(os.path.join(ROOT,"rosa_run_results.csv"),"w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)


if __name__=="__main__": main()
