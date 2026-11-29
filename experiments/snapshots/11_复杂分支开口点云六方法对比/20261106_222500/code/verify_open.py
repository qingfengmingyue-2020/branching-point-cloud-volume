# -*- coding: utf-8 -*-
"""Independent verification of the two open-case six-method results."""
import os, csv, json, hashlib, math
import numpy as np
import open3d as o3d

ROOT = r"E:\论文实验\11_复杂分支开口点云六方法对比\20261106_222500"
FROZEN = os.path.join(ROOT, "code", "program_v5_closure.py")


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def read_csv(path):
    return list(csv.DictReader(open(path,encoding="utf-8-sig")))


def main():
    inputs=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
    checks=[]; failures=[]; consistency=[]
    for i,e in enumerate(inputs):
        model=e["model"]; full=os.path.join(ROOT,"results",f"{i+1:02d}_Full_pipeline")
        pts=np.asarray(o3d.io.read_point_cloud(e["input_path"]).points)
        # Full labels
        z=np.load(os.path.join(full,"分割标签与原始点索引.npz")); lab=z["labels"]
        label_ok=len(lab)==len(pts) and int(np.bincount(lab).sum())==len(pts) and lab.min()>=0
        overview=np.asarray(o3d.io.read_point_cloud(os.path.join(full,"彩色分割总览.pcd")).points)
        overview_ok=len(overview)==len(pts) and np.allclose(overview,pts,atol=1e-8)
        mapping=json.load(open(os.path.join(full,"标签颜色对应表.json"),encoding="utf-8"))
        part_ok=True; source_ok=True; trap_max=0.0; part_sum=0.0
        for m in mapping:
            lab_id=int(m["label"]); ids=np.flatnonzero(lab==lab_id)
            pp=os.path.join(full,"部件点云",m["part_pcd"])
            arr=np.asarray(o3d.io.read_point_cloud(pp).points)
            if len(arr)!=len(ids) or not np.allclose(arr,pts[ids],atol=1e-8): part_ok=False
            zd=np.load(os.path.join(full,"部件分析",m["name"],"切片数据.npz"))
            si=zd["source_indices"]
            if len(si) and (si.min()<0 or si.max()>=len(pts) or not np.isin(si,ids).all()): source_ok=False
            lr=read_csv(os.path.join(full,"部件分析",m["name"],"逐层面积.csv"))
            areas=np.array([float(x["area_m2"]) for x in lr]); pos=np.array([float(x["s_m"]) for x in lr])
            dz=np.diff(pos); trap=float(np.sum(0.5*(areas[:-1]+areas[1:])*dz)) if len(areas)>1 else 0.0
            intv=float(sum(float(x["interval_volume_m3"]) for x in lr)); trap_max=max(trap_max,abs(trap-intv))
        # part volumes from CSV
        pr=read_csv(os.path.join(full,"部件体积.csv")); pvol=sum(float(x["volume_m3"]) for x in pr)
        rec=json.load(open(os.path.join(full,"计算记录.json"),encoding="utf-8"))
        checks.append({"model":model,"full_labels_complete":bool(label_ok),"full_overview_match":bool(overview_ok),
                       "full_part_coordinates_match":bool(part_ok),"full_layer_source_indices_valid":bool(source_ok),
                       "full_parts_point_sum":int(sum(int(x["point_count"]) for x in pr)),"input_points":len(pts),
                       "full_trapezoid_diff_m3":float(trap_max),"full_part_volume_sum_diff_m3":float(abs(pvol-float(rec["volume_m3"]))),
                       "full_error_recompute_diff_pct":float(abs(100*(float(rec["volume_m3"])-float(e["reference_volume_m3"]))/float(e["reference_volume_m3"])-float(rec["signed_relative_error_pct"])))})
        if not (label_ok and overview_ok and part_ok and source_ok): failures.append({"model":model,"check":"full_geometry_or_labels"})
        if int(sum(int(x["point_count"]) for x in pr))!=len(pts): failures.append({"model":model,"check":"full_part_sum"})
        if trap_max>1e-9: failures.append({"model":model,"check":"full_trapezoid"})
        if abs(pvol-float(rec["volume_m3"]))>1e-9: failures.append({"model":model,"check":"full_volume_sum"})
        # No-seg vs PCA layer consistency
        no=read_csv(os.path.join(ROOT,"results",f"{i+1:02d}_No_decomposition","layers.csv"))
        pca=read_csv(os.path.join(ROOT,"results",f"{i+1:02d}_PCA_2D_convex","layers.csv"))
        pos_equal=len(no)==len(pca) and all(abs(float(a["s_m"])-float(b["s_m"]))<1e-12 for a,b in zip(no,pca))
        count_equal=len(no)==len(pca) and all(int(a["raw_point_count"])==int(b["raw_point_count"]) for a,b in zip(no,pca))
        frame_no=json.load(open(os.path.join(ROOT,"results",f"{i+1:02d}_No_decomposition","frame.json"),encoding="utf-8"))
        frame_pca=json.load(open(os.path.join(ROOT,"results",f"{i+1:02d}_PCA_2D_convex","frame.json"),encoding="utf-8"))
        frame_ok=frame_no==frame_pca
        consistency.append({"model":model,"layer_positions_equal":bool(pos_equal),"layer_counts_equal":bool(count_equal),"frame_equal":bool(frame_ok)})
        if not (pos_equal and count_equal and frame_ok): failures.append({"model":model,"check":"no_vs_pca_frame"})
        # Voxel formula
        vd=json.load(open(os.path.join(ROOT,"results",f"{i+1:02d}_Voxel_fill","details.json"),encoding="utf-8"))
        vox=(vd["filled_voxels"]-0.5*vd["surface_voxels"])*vd["voxel_m"]**3
        vr=json.load(open(os.path.join(ROOT,"results",f"{i+1:02d}_Voxel_fill","result.json"),encoding="utf-8"))
        if abs(vox-float(vr["volume_m3"]))>1e-12:
            failures.append({"model":model,"check":"voxel_formula"})
        # Poisson details presence
        pd=json.load(open(os.path.join(ROOT,"results",f"{i+1:02d}_Poisson_PCL","details.json"),encoding="utf-8"))
        if not all(k in pd for k in ["boundary_edges","nonmanifold_edges","inconsistent_edges","degenerate_triangles","mesh_sha256"]):
            failures.append({"model":model,"check":"poisson_quality_fields"})
    out={"checks":checks,"no_vs_pca":consistency,"failed_checks":failures,"input_hashes_match":all(sha(x["input_path"])==x["input_sha256"] for x in inputs),
         "program_sha256":sha(FROZEN),"expected_program_sha256":"eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470",
         "not_checked":["No-seg/PCA layer area equality (only frame and layer positions/counts are required to match)","Poisson geometric correctness beyond reported quality counts"]}
    json.dump(out,open(os.path.join(ROOT,"validation_checks.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print("checks",len(checks),"consistency",consistency,"failures",len(failures))


if __name__=="__main__": main()
