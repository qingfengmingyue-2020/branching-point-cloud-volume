# -*- coding: utf-8 -*-
"""Export rule-branch ROSA labels/volumes with complete stage timing."""
import os,csv,json,time,shutil
import numpy as np,open3d as o3d,networkx as nx
import animal_common as ac

ROOT=r"E:\论文实验\16_ROSA规则分支补测计时\20261107_091500"; SRC=r"D:\rosa16_inputs"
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
 ENG={"01_Y形_零壁厚_闭合":"Y-shaped","02_十字交叉型_零壁厚_闭合":"Cross","03_树状_零壁厚_闭合":"Tree","04_主根型_零壁厚_闭合":"Root","01_Y形_零壁厚_全部末端开口":"Y-shaped-open","02_十字交叉型_零壁厚_全部末端开口":"Cross-open","03_树状_零壁厚_全部末端开口":"Tree-open","04_主根型_零壁厚_全部末端开口":"Root-open"}
 pre={r["model"]:r for r in csv.DictReader(open(os.path.join(ROOT,"preprocess_times.csv"),encoding="utf-8-sig"))}
 out=[]
 for i,r in enumerate(rows):
  G=read_cg(os.path.join(SRC,"case%02d.skeleton.cg"%i)); pts=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(float)
  sm={}
  for line in open(os.path.join(SRC,"case%02d.summary.txt"%i),encoding="ascii"):
   if "=" in line:k,v=line.strip().split("=",1);sm[k]=v
  t=time.perf_counter();labels,paths,pos=ac.labels_from_graph(pts,G,0.01);map_s=time.perf_counter()-t
  pre_s=float(pre[r["model"]]["preprocessing_seconds"]); stage_s=float(sm["stage_seconds"]); seg=pre_s+stage_s+map_s
  det,rp=ac.export("rosa",{**r,"english":ENG[r["model"]],"reference_volume_m3":float(r["reference_volume_m3"]),"point_count":int(r["point_count"])},pts,labels,seg,G,
    extra={"rosa_nodes":G.number_of_nodes(),"rosa_edges":G.number_of_edges(),"branches":len(paths),"preprocessing_seconds":pre_s,"rosa_stage_seconds":stage_s,"mapping_seconds":map_s,"matlab_read_seconds":float(sm["read_seconds"]),"cg_write_seconds":float(sm["write_seconds"]),"noff_write_seconds":float(pre[r["model"]]["noff_write_seconds"]),"random_seed":0,"time_scope":"segmentation=Python preprocessing + MATLAB ROSA stages + Python mapping; excludes input read, NOFF read/write, CG export, MATLAB startup, result export"})
  det["segmentation_seconds"]=seg;det["total_core_seconds"]=seg+float(det["volume_seconds"])
  json.dump(det,open(rp,"w",encoding="utf-8"),ensure_ascii=False,indent=2)
  base=os.path.join(ROOT,"segmentations","rosa",ENG[r["model"]]);os.makedirs(base,exist_ok=True)
  with open(os.path.join(base,"nodes.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["node","x","y","z","degree"])
   for n in G.nodes:
    p=pos[n];w.writerow([int(n),p[0],p[1],p[2],G.degree(n)])
  with open(os.path.join(base,"edges.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["u","v"])
   for a,b in G.edges:w.writerow([int(a),int(b)])
  shutil.copy2(os.path.join(SRC,"case%02d.skeleton.cg"%i),os.path.join(base,"skeleton.cg"));shutil.copy2(os.path.join(SRC,"case%02d.summary.txt"%i),os.path.join(base,"summary.txt"))
  out.append({"model":r["model"],"english":ENG[r["model"]],"volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":seg,"vol_s":det["volume_seconds"],"total":seg+float(det["volume_seconds"]),"result_path":rp,"nodes":G.number_of_nodes(),"edges":G.number_of_edges(),"pre_s":pre_s,"stage_s":stage_s,"map_s":map_s})
  print(r["model"],"parts",det["parts"],"err",det["signed_relative_error_pct"],"seg",seg,"vol",det["volume_seconds"],flush=True)
 with open(os.path.join(ROOT,"rosa16_run_results.csv"),"w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

if __name__=="__main__": main()
