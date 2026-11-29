# -*- coding: utf-8 -*-
"""Reconstruct and audit ROSA NOFF preprocessing (no algorithm change)."""
import os, csv, json, hashlib, time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_205700"
OLD_RULE = r"E:\论文实验\09_分割策略统一对比\20261106_181800"
OLD_ANIMAL = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
RULE_DIR = r"D:\segmentation_build\rosa_inputs"
ANIMAL_DIR = r"D:\animal10_work\rosa_inputs"


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def read_off(path):
    with open(path,encoding="ascii",errors="replace") as f:
        lines=f.read().splitlines()
    n=int(lines[1].split()[0]); pts=[]; nor=[]
    for line in lines[2:2+n]:
        a=[float(x) for x in line.split()[:6]]; pts.append(a[:3]); nor.append(a[3:6])
    return np.asarray(pts,float),np.asarray(nor,float)


def input_points(path):
    return np.asarray(o3d.io.read_point_cloud(path).points,float)


def write_noff(points,normals,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,"w",encoding="ascii") as f:
        f.write("NOFF\n%d 0\n"%len(points))
        for p,n in zip(points,normals): f.write("%.9f %.9f %.9f %.9f %.9f %.9f\n"%tuple(list(p)+list(n)))


def build(path_out, points, voxel, cap, normal_radius):
    pcd=o3d.geometry.PointCloud(); pcd.points=o3d.utility.Vector3dVector(points)
    down=pcd.voxel_down_sample(voxel); dp=np.asarray(down.points,float)
    pre=len(dp)
    if pre>cap:
        idx=np.linspace(0,pre-1,cap).astype(int); dp=dp[idx]
    q=o3d.geometry.PointCloud(); q.points=o3d.utility.Vector3dVector(dp)
    q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius,max_nn=30))
    q.orient_normals_consistent_tangent_plane(20)
    n=np.asarray(q.normals,float)
    write_noff(dp,n,path_out)
    return dp,n,pre


def stats(pts,nor,orig):
    nn=cKDTree(pts).query(pts,k=2)[0][:,1]
    return {"points":len(pts),"bbox_min":json.dumps(np.min(pts,axis=0).round(9).tolist()),
            "bbox_max":json.dumps(np.max(pts,axis=0).round(9).tolist()),
            "original_bbox_min":json.dumps(np.min(orig,axis=0).round(9).tolist()),
            "original_bbox_max":json.dumps(np.max(orig,axis=0).round(9).tolist()),
            "nn_median_m":repr(float(np.median(nn))),"nn_min_m":repr(float(np.min(nn))),
            "normal_median_norm":repr(float(np.median(np.linalg.norm(nor,axis=1)))),
            "normal_min_norm":repr(float(np.min(np.linalg.norm(nor,axis=1)))),
            "normal_max_norm":repr(float(np.max(np.linalg.norm(nor,axis=1)))),
            "normal_nan":int(np.sum(~np.isfinite(nor))),"points_nan":int(np.sum(~np.isfinite(pts))),
            "duplicate_points":int(len(pts)-len(np.unique(np.round(pts,9),axis=0))),
            "finite":bool(np.isfinite(pts).all() and np.isfinite(nor).all())}


def main():
    os.makedirs(os.path.join(EXP,"audit"),exist_ok=True)
    rule_manifest=list(csv.DictReader(open(os.path.join(OLD_RULE,"input_manifest.csv"),encoding="utf-8-sig",errors="replace")))
    # rule input manifest at 175603 has 8 original inputs
    old175=r"E:\论文实验\09_分割策略统一对比\20261106_175603\input_manifest.csv"
    rule_inputs={r["model"]:r for r in csv.DictReader(open(old175,encoding="utf-8-sig",errors="replace"))}
    animal_inputs=list(csv.DictReader(open(os.path.join(OLD_ANIMAL,"input_manifest.csv"),encoding="utf-8-sig")))
    rows=[]; recon=[]
    # rule
    for i in range(8):
        case=next(k for k,v in enumerate(rule_inputs) if k==i) if False else list(rule_inputs)[i]
        r=rule_inputs[case]; model=case
        orig=input_points(r["input_path"])
        noff=os.path.join(RULE_DIR,"case%02d.off"%i)
        pts,nor=read_off(noff)
        # reconstruct to get pre-cap count and compare
        tmp=os.path.join(EXP,"audit","recon_rule_%02d.off"%i)
        dp,dn,pre=build(tmp,orig,0.05,3500,0.10)
        same_pts=np.allclose(dp,pts,atol=1e-9); same_norm=np.allclose(dn,nor,atol=1e-7)
        s=stats(pts,nor,orig); s.update({"experiment":"rule_branch_181800","model":model,"voxel_m":0.05,"cap":3500,"points_before_cap":pre,
            "sampling_method":"voxel_down_sample then np.linspace uniform index cap","random_seed":"none",
            "normal_method":"Open3D estimate_normals radius=0.10 max_nn=30; orient_normals_consistent_tangent_plane(20)",
            "source_script":"not preserved; ad-hoc Python in 181800 session; reconstructed by preprocess_rosa.py",
            "source_noff":noff,"source_noff_sha256":sha(noff),"reconstructed_points_equal":bool(same_pts),"reconstructed_normals_equal":bool(same_norm),
            "file_mtime":__import__("datetime").datetime.fromtimestamp(os.path.getmtime(noff)).isoformat()})
        rows.append(s)
    # animal
    for i,r in enumerate(animal_inputs):
        orig=input_points(r["input_path"])
        noff=os.path.join(ANIMAL_DIR,"animal%02d.off"%i)
        pts,nor=read_off(noff)
        tmp=os.path.join(EXP,"audit","recon_animal_%02d.off"%i)
        dp,dn,pre=build(tmp,orig,0.06,1500,0.12)
        same_pts=np.allclose(dp,pts,atol=1e-9); same_norm=np.allclose(dn,nor,atol=1e-7)
        s=stats(pts,nor,orig); s.update({"experiment":"animal_10_204500","model":r["english"],"voxel_m":0.06,"cap":1500,"points_before_cap":pre,
            "sampling_method":"voxel_down_sample then np.linspace uniform index cap","random_seed":"none",
            "normal_method":"Open3D estimate_normals radius=0.12 max_nn=30; orient_normals_consistent_tangent_plane(20)",
            "source_script":"not preserved; ad-hoc PowerShell/Python in 10_204500 session; reconstructed by preprocess_rosa.py",
            "source_noff":noff,"source_noff_sha256":sha(noff),"reconstructed_points_equal":bool(same_pts),"reconstructed_normals_equal":bool(same_norm),
            "file_mtime":__import__("datetime").datetime.fromtimestamp(os.path.getmtime(noff)).isoformat()})
        rows.append(s)
    fields=list(rows[0])
    with open(os.path.join(EXP,"preprocessing_audit.csv"),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("rows",len(rows)); print("rule recon",[(r["model"],r["reconstructed_points_equal"],r["reconstructed_normals_equal"]) for r in rows[:8]])
    print("animal recon",[(r["model"],r["reconstructed_points_equal"],r["reconstructed_normals_equal"]) for r in rows[8:]])


if __name__=="__main__": main()
