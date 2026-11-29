# -*- coding: utf-8 -*-
"""Verify new LBC/LCCP labels and reused Proposed/No results."""
import os, csv, json, hashlib
import numpy as np
import open3d as o3d

ROOT=r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
OLD=r"E:\论文实验\11_复杂分支开口点云六方法对比\20261106_222500"
FROZEN=os.path.join(ROOT,"code","program_v5_closure.py")


def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()


def main():
 inputs=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
 checks=[]; failed=[]
 for e in inputs:
  pts=np.asarray(o3d.io.read_point_cloud(e["input_path"]).points)
  for method in ["lbc","lccp"]:
   base=os.path.join(ROOT,"segmentations",method,e["english"]); lab=np.load(os.path.join(base,"labels.npy")); layers=json.load(open(os.path.join(base,"layers.json"),encoding="utf-8"))
   counts=np.bincount(lab); label_ok=len(lab)==len(pts) and lab.min()>=0 and int(counts.sum())==len(pts)
   part_ok=True
   for j in range(int(lab.max())+1):
    p=os.path.join(base,"parts","part_%03d.pcd"%j)
    if not os.path.exists(p): part_ok=False; continue
    arr=np.asarray(o3d.io.read_point_cloud(p).points)
    if len(arr)!=int((lab==j).sum()) or not np.allclose(arr,pts[lab==j],atol=1e-8): part_ok=False
   ov=np.asarray(o3d.io.read_point_cloud(os.path.join(base,"segmentation_overview.pcd")).points)
   overview_ok=len(ov)==len(pts) and np.allclose(ov,pts,atol=1e-8)
   idx_ok=True; trap=0.0; total=0.0
   for ls in layers.values():
    a=np.array([x["area_m2"] for x in ls],float); dz=np.array([x["interval_to_next_m"] for x in ls[:-1]],float)
    t=float(np.sum(0.5*(a[:-1]+a[1:])*dz)) if len(a)>1 else 0.0
    iv=float(sum(x["interval_volume_m3"] for x in ls)); trap=max(trap,abs(t-iv)); total+=iv
    for x in ls:
     gi=x.get("source_global_indices",[])
     if gi and (min(gi)<0 or max(gi)>=len(pts)): idx_ok=False
   res=json.load(open(os.path.join(base,"result.json"),encoding="utf-8")); err2=100*(float(res["computed_volume_m3"])-float(e["reference_volume_m3"]))/float(e["reference_volume_m3"])
   item={"model":e["english"],"method":method,"labels_complete":bool(label_ok),"part_geometry_match":bool(part_ok),"overview_match":bool(overview_ok),"layer_indices_valid":bool(idx_ok),
         "max_trapezoid_diff_m3":float(trap),"part_sum_diff_m3":float(abs(total-float(res["computed_volume_m3"]))),"error_recompute_diff_pct":float(abs(err2-float(res["signed_relative_error_pct"])))}
   checks.append(item)
   for k in ["labels_complete","part_geometry_match","overview_match","layer_indices_valid"]:
    if not item[k]: failed.append({"model":e["english"],"method":method,"check":k})
   if item["max_trapezoid_diff_m3"]>1e-9: failed.append({"model":e["english"],"method":method,"check":"trapezoid"})
   if item["part_sum_diff_m3"]>1e-9: failed.append({"model":e["english"],"method":method,"check":"part_sum"})
   if item["error_recompute_diff_pct"]>1e-9: failed.append({"model":e["english"],"method":method,"check":"error"})
  # reused
  for method,om in [("proposed_thickness","Full_pipeline"),("no_segmentation","No_decomposition")]:
   oldrow=next(r for r in csv.DictReader(open(os.path.join(ROOT,"run_results.csv"),encoding="utf-8-sig")) if r["model"]==e["english"] and r["method"]==method)
   p=oldrow["source_result"]+os.sep+("计算记录.json" if om=="Full_pipeline" else "result.json")
   checks.append({"model":e["english"],"method":method,"reused_source_exists":os.path.exists(p),"reused_result_hash_match":sha(p)==oldrow["source_result_sha256"],"input_hash_match":sha(e["input_path"])==e["input_sha256"]})
   if not os.path.exists(p) or sha(p)!=oldrow["source_result_sha256"]: failed.append({"model":e["english"],"method":method,"check":"reused_hash"})
 out={"checks":checks,"failed_checks":failed,"input_hashes_match":all(sha(e["input_path"])==e["input_sha256"] for e in inputs),
      "program_sha256":sha(FROZEN),"expected_program_sha256":"eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470",
      "not_checked":["Reused Proposed/No decompositions were not re-segmented; only source path/hash/input/ref were checked","No independent part truth / IoU"]}
 json.dump(out,open(os.path.join(ROOT,"validation_checks.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
 print("checks",len(checks),"failed",len(failed))


if __name__=="__main__": main()
