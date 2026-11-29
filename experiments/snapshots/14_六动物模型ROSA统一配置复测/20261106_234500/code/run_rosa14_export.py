# -*- coding: utf-8 -*-
"""Export ROSA successes from animal retest."""
import os,csv,json,time,shutil
import numpy as np,open3d as o3d,networkx as nx
import animal_common as ac

ROOT=r"E:\论文实验\14_六动物模型ROSA统一配置复测\20261106_234500"; SRC=r"D:\animal14_rosa"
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
  cg=os.path.join(SRC,"animal%02d.skeleton.cg"%i); sm=os.path.join(SRC,"animal%02d.summary.txt"%i)
  if not os.path.exists(cg):
   out.append({"english":r["english"],"status":"failed_recenter","volume":"","err":"","parts":"","seg":"","vol_s":"","core":"","result_path":"","nodes":"","edges":""}); continue
  G=read_cg(cg); pts=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(float)
  t=time.perf_counter(); labels,paths,pos=ac.labels_from_graph(pts,G,0.01); map_s=time.perf_counter()-t
  summary={}
  for line in open(sm,encoding="ascii"):
   if "=" in line:k,v=line.strip().split("=",1);summary[k]=v
  seg=float(summary["matlab_seconds"])+map_s
  det,rp=ac.export("rosa",{**r,"reference_volume_m3":float(r["reference_volume_m3"]),"point_count":int(r["point_count"])},pts,labels,seg,G,
    extra={"rosa_nodes":G.number_of_nodes(),"rosa_edges":G.number_of_edges(),"branches":len(paths),"matlab_seconds":float(summary["matlab_seconds"]),"mapping_seconds":map_s,"preprocess":"0.05 m/3500/radius0.10","time_scope":"MATLAB internal read+stages + Python mapping; excludes MATLAB startup/export"})
  base=os.path.join(ROOT,"segmentations","rosa",r["english"]); os.makedirs(base,exist_ok=True)
  with open(os.path.join(base,"nodes.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["node","x","y","z","degree"])
   for n in G.nodes:
    p=pos[n];w.writerow([int(n),p[0],p[1],p[2],G.degree(n)])
  with open(os.path.join(base,"edges.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["u","v"])
   for a,b in G.edges:w.writerow([int(a),int(b)])
  shutil.copy2(cg,os.path.join(base,"skeleton.cg"));shutil.copy2(sm,os.path.join(base,"summary.txt"))
  out.append({"english":r["english"],"status":"ok","volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":seg,"vol_s":det["volume_seconds"],"core":det["core_seconds"],"result_path":rp,"nodes":G.number_of_nodes(),"edges":G.number_of_edges()})
  print(r["english"],"nodes",G.number_of_nodes(),"edges",G.number_of_edges(),"parts",det["parts"],"err",det["signed_relative_error_pct"],flush=True)
 with open(os.path.join(ROOT,"rosa_run_results.csv"),"w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)


if __name__=="__main__": main()
