# -*- coding: utf-8 -*-
"""Independent verification of LBC labels, part geometry, layer indices and integration."""
import os, csv, json, hashlib, math
import numpy as np
import open3d as o3d

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
FROZEN = r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def main():
    rows=list(csv.DictReader(open(os.path.join(EXP,"run_results.csv"),encoding="utf-8-sig")))
    inputs={r["model"]:r for r in csv.DictReader(open(os.path.join(EXP,"input_manifest.csv"),encoding="utf-8-sig"))}
    checks=[]; failures=[]
    for r in rows:
        if r["method"]!="lbc_skeleton_guided": continue
        model=r["model"]; base=os.path.join(EXP,"segmentations","lbc",model)
        pts=np.asarray(o3d.io.read_point_cloud(inputs[model]["input_path"]).points)
        lab=np.load(os.path.join(base,"labels.npy")); layers=json.load(open(os.path.join(base,"layers.json"),encoding="utf-8"))
        counts=np.bincount(lab); labels_ok=len(lab)==len(pts) and lab.min()>=0 and int(counts.sum())==len(pts)
        part_geom_ok=True; part_counts_ok=True
        for p in range(int(lab.max())+1):
            ids=np.flatnonzero(lab==p); pp=os.path.join(base,"parts","part_%03d.pcd"%p)
            if not os.path.exists(pp): part_geom_ok=False; continue
            arr=np.asarray(o3d.io.read_point_cloud(pp).points)
            if len(arr)!=len(ids) or not np.allclose(arr,pts[ids],atol=1e-9): part_geom_ok=False
            part_counts_ok &= len(ids)>0
        ov=np.asarray(o3d.io.read_point_cloud(os.path.join(base,"segmentation_overview.pcd")).points)
        overview_ok=len(ov)==len(pts) and np.allclose(ov,pts,atol=1e-9)
        max_g=-1; indices_ok=True; trap_diff=0.0; interval_sum=0.0
        for pkey,ls in layers.items():
            areas=np.array([x["area_m2"] for x in ls],float); dz=np.array([x["interval_to_next_m"] for x in ls[:-1]],float)
            trap=float(np.sum(0.5*(areas[:-1]+areas[1:])*dz)) if len(areas)>1 else 0.0
            intv=float(sum(x["interval_volume_m3"] for x in ls))
            interval_sum+=intv; trap_diff=max(trap_diff,abs(trap-intv))
            for x in ls:
                gi=x.get("source_global_indices",[])
                if gi:
                    max_g=max(max_g,max(gi))
                    if min(gi)<0 or max(gi)>=len(pts): indices_ok=False
        total=float(r["computed_volume_m3"]); ref=float(r["reference_volume_m3"])
        err=100*(total-ref)/ref; err_ok=abs(err-float(r["signed_relative_error_pct"]))<1e-9
        sum_ok=abs(interval_sum-total)<1e-9
        item={"model":model,"labels_length_ok":bool(labels_ok),"labels_sum_equals_points":bool(int(counts.sum())==len(pts)),
              "part_point_counts_positive":bool(part_counts_ok),"part_coordinates_match":bool(part_geom_ok),
              "overview_coordinates_match":bool(overview_ok),"layer_global_indices_valid":bool(indices_ok),
              "max_global_index":int(max_g),"trapezoid_vs_interval_diff_m3":float(trap_diff),
              "part_sum_vs_total_diff_m3":float(abs(interval_sum-total)),"error_recomputed_diff_pct":float(abs(err-float(r["signed_relative_error_pct"]))),
              "program_hash_ok":sha(FROZEN)=="eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470"}
        checks.append(item)
        for k in ["labels_length_ok","labels_sum_equals_points","part_point_counts_positive","part_coordinates_match","overview_coordinates_match","layer_global_indices_valid","program_hash_ok"]:
            if not item[k]: failures.append({"model":model,"check":k})
    fam={}
    for r in inputs.values():
        fam.setdefault(r["family"],{})[r["variant"]]=r["reference_volume_m3"]
    refs_equal=all(abs(float(x["闭合"])-float(x["全部末端开口"]))<1e-15 for x in fam.values())
    out={"checks":checks,"failed_checks":failures,"closed_open_references_equal":bool(refs_equal),
         "program_sha256":sha(FROZEN),"expected_program_sha256":"eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470",
         "input_hashes_match":all(sha(inputs[m]["input_path"])==inputs[m]["input_sha256"] for m in inputs),
         "notes":["layer source_global_indices refer to original PCD point order","trapezoid uses area_m2 and actual adjacent s_m spacing"]}
    json.dump(out,open(os.path.join(EXP,"validation_checks.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print("failed",len(failures),"refs",refs_equal,"max_g",max(x["max_global_index"] for x in checks))


if __name__=="__main__": main()
