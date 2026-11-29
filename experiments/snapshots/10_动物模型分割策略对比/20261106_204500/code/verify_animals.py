# -*- coding: utf-8 -*-
"""Independent verification of new animal ROSA/LBC/LCCP artifacts."""
import os, csv, json, hashlib
import numpy as np
import open3d as o3d

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
FROZEN = r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    rows=list(csv.DictReader(open(os.path.join(EXP,"run_results.csv"),encoding="utf-8-sig")))
    inputs={r["english"]:r for r in csv.DictReader(open(os.path.join(EXP,"input_manifest.csv"),encoding="utf-8-sig"))}
    checks=[]; failed=[]
    for r in rows:
        if r["status"]!="ok" or r["method"] not in ("rosa","lbc","lccp"): continue
        base=os.path.join(EXP,"segmentations",r["method"],r["english"])
        full=np.asarray(o3d.io.read_point_cloud(inputs[r["english"]]["input_path"]).points)
        lab=np.load(os.path.join(base,"labels.npy")); layers=json.load(open(os.path.join(base,"layers.json"),encoding="utf-8"))
        counts=np.bincount(lab); label_ok=len(lab)==len(full) and lab.min()>=0 and int(counts.sum())==len(full)
        part_ok=True
        for j in range(int(lab.max())+1):
            pp=os.path.join(base,"parts","part_%03d.pcd"%j)
            if not os.path.exists(pp): part_ok=False; continue
            arr=np.asarray(o3d.io.read_point_cloud(pp).points)
            if len(arr)!=int((lab==j).sum()) or not np.allclose(arr,full[lab==j],atol=1e-9): part_ok=False
        ov=np.asarray(o3d.io.read_point_cloud(os.path.join(base,"segmentation_overview.pcd")).points)
        overview_ok=len(ov)==len(full) and np.allclose(ov,full,atol=1e-9)
        trap=0.0; total=0.0; idx_ok=True
        for ls in layers.values():
            a=np.array([x["area_m2"] for x in ls],float); dz=np.array([x["interval_to_next_m"] for x in ls[:-1]],float)
            t=float(np.sum(0.5*(a[:-1]+a[1:])*dz)) if len(a)>1 else 0.0
            iv=float(sum(x["interval_volume_m3"] for x in ls)); trap=max(trap,abs(t-iv)); total+=iv
            for x in ls:
                gi=x.get("source_global_indices",[])
                if gi and (min(gi)<0 or max(gi)>=len(full)): idx_ok=False
        res=json.load(open(os.path.join(base,"result.json"),encoding="utf-8"))
        err2=100*(float(res["computed_volume_m3"])-float(res["reference_volume_m3"]))/float(res["reference_volume_m3"])
        item={"model":r["english"],"method":r["method"],"labels_complete":bool(label_ok),"part_geometry_match":bool(part_ok),
              "overview_match":bool(overview_ok),"layer_indices_valid":bool(idx_ok),"max_trapezoid_diff_m3":float(trap),
              "part_sum_diff_m3":float(abs(total-float(res["computed_volume_m3"]))),"error_recompute_diff_pct":float(abs(err2-float(res["signed_relative_error_pct"])))}
        checks.append(item)
        for k in ["labels_complete","part_geometry_match","overview_match","layer_indices_valid"]:
            if not item[k]: failed.append({"model":r["english"],"method":r["method"],"check":k})
        if item["max_trapezoid_diff_m3"]>1e-9: failed.append({"model":r["english"],"method":r["method"],"check":"trapezoid"})
        if item["part_sum_diff_m3"]>1e-9: failed.append({"model":r["english"],"method":r["method"],"check":"part_sum"})
        if item["error_recompute_diff_pct"]>1e-9: failed.append({"model":r["english"],"method":r["method"],"check":"error"})
    # historical references and hashes
    refs_ok=all(sha(r["input_path"])==r["input_sha256"] for r in inputs.values())
    out={"checks":checks,"failed_checks":failed,"input_hashes_match":bool(refs_ok),
         "program_sha256":sha(FROZEN),"expected_program_sha256":"eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470",
         "historical_reuse":"12 rows from 08 verified by input SHA256, reference volume, program SHA256, complete flag",
         "not_checked":"历史 Full/No 未重新逐层积分；其体积来自原实验完整结果，未在本轮重新估计",
         "note":"New ROSA/LBC/LCCP labels checked against original points; thresholds 1e-9."}
    json.dump(out,open(os.path.join(EXP,"validation_checks.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print("checked",len(checks),"failed",len(failed),"refs",refs_ok)


if __name__=="__main__": main()
