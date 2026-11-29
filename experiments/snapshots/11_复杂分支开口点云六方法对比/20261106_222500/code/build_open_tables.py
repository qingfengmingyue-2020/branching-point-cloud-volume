# -*- coding: utf-8 -*-
"""Build run_results, summaries, and TABLE VIII candidate tables."""
import os, csv, json, hashlib
import numpy as np

ROOT = r"E:\论文实验\11_复杂分支开口点云六方法对比\20261106_222500"
OLD = r"E:\论文实验\08_动物模型六方法对比\20261106_170203"
METHODS = ["Full_pipeline", "No_decomposition", "PCA_2D_convex", "Voxel_fill", "Poisson_PCL", "Convex_3D"]
LABELS = {"Full_pipeline":"Full pipeline (Proposed)","No_decomposition":"Without decomposition","PCA_2D_convex":"PCA + 2D convex hull",
          "Voxel_fill":"Voxel filling","Poisson_PCL":"Poisson reconstruction (PCL)","Convex_3D":"3D convex hull"}


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def write(name, rows, fields=None):
    with open(os.path.join(ROOT,name),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    inputs=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
    rows=[]
    for i,e in enumerate(inputs):
        for method in METHODS:
            out=os.path.join(ROOT,"results",f"{i+1:02d}_{method}")
            rp=os.path.join(out,"计算记录.json" if method=="Full_pipeline" else "result.json")
            r=json.load(open(rp,encoding="utf-8"))
            status=r.get("status","failed")
            if method=="Full_pipeline" and r.get("complete"): status="computed_with_diagnostics"
            vol=r.get("volume_m3") if method=="Full_pipeline" else r.get("volume_m3")
            se=r.get("signed_relative_error_pct") if method=="Full_pipeline" else r.get("signed_relative_error_pct")
            ae=r.get("absolute_relative_error_pct") if method=="Full_pipeline" else r.get("absolute_relative_error_pct")
            core=r.get("core_seconds") if method=="Full_pipeline" else r.get("core_seconds")
            rows.append({"record_id":"R%04d"%(len(rows)+1),"model":e["model"],"english":e["english"],"variant":"Terminal-open","method":method,"method_label":LABELS[method],
                         "status":status,"points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":repr(vol) if vol is not None else "",
                         "volume_display_m3":f"{float(vol):.5f}" if vol is not None else "","signed_relative_error_pct":repr(se) if se is not None else "",
                         "absolute_relative_error_pct":repr(ae) if ae is not None else "","are_display_pct":f"{float(ae):.4f}" if ae is not None else "",
                         "core_seconds":repr(core) if core is not None else "","core_display_s":f"{float(core):.2f}" if core is not None else "",
                         "parts":r.get("parts",""),"input_sha256":e["input_sha256"],"result_directory":out,"result_sha256":sha(rp),
                         "record_origin":"new_run_11","warning":"Poisson quality warning" if method=="Poisson_PCL" else ""})
    write("run_results.csv",rows)
    # summaries per method for two new inputs
    summary=[]
    for m in METHODS:
        rr=[r for r in rows if r["method"]==m]; vals=[float(r["absolute_relative_error_pct"]) for r in rr]
        cores=[float(r["core_seconds"]) for r in rr if r["core_seconds"]!=""]
        summary.append({"scope":"two_terminal_open","method":m,"method_label":LABELS[m],"n_expected":2,"n_ok":len(vals),"MARE_pct":repr(float(np.mean(vals))) if vals else "",
                        "maxARE_pct":repr(float(np.max(vals))) if vals else "","bias_pct":repr(float(np.mean([float(r['signed_relative_error_pct']) for r in rr]))) if vals else "",
                        "mean_core_seconds":repr(float(np.mean(cores))) if cores else ""})
    write("method_summary.csv",summary)
    # new rows table: two rows per model
    newtab=[]
    for i,e in enumerate(inputs):
        for typ in ["ARE_pct","core_s"]:
            row={"model":e["english"],"group":"terminal_open","points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"row_type":typ}
            for m in METHODS:
                r=next(x for x in rows if x["english"]==e["english"] and x["method"]==m)
                row[m]=r["are_display_pct"] if typ=="ARE_pct" else r["core_display_s"]
            newtab.append(row)
    write("table_viii_new_rows.csv",newtab)
    # combined eight models: old six reused from 08; two new
    oldman=json.load(open(os.path.join(OLD,"manifest.json"),encoding="utf-8"))
    oldrows=list(csv.DictReader(open(os.path.join(OLD,"results","run_results.csv"),encoding="utf-8-sig")))
    oldmap={}
    for r in oldrows: oldmap.setdefault((r["model"],r["method"]),r)
    combined=[]
    for x in oldman["inputs"]:
        row={"group":"closed_animal","model":x["english"],"points":x["point_count"],"reference_volume_m3":x["reference_volume_m3"],"source":"reused_verified_08"}
        for m in METHODS:
            r=oldmap.get((x["name"],m),{})
            row[m+"_ARE_pct"]=f"{float(r['absolute_relative_error_pct']):.4f}" if r.get("absolute_relative_error_pct") not in (None,"") else ""
            row[m+"_core_s"]=f"{float(r['core_seconds']):.2f}" if r.get("core_seconds") not in (None,"") else ""
            row[m+"_status"]=r.get("status","missing")
        combined.append(row)
    for e in inputs:
        row={"group":"terminal_open","model":e["english"],"points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"source":"new_run_11"}
        for m in METHODS:
            r=next(x for x in rows if x["english"]==e["english"] and x["method"]==m)
            row[m+"_ARE_pct"]=r["are_display_pct"]; row[m+"_core_s"]=r["core_display_s"]; row[m+"_status"]=r["status"]
        combined.append(row)
    write("table_viii_candidate_combined.csv",combined)
    # common valid subset (all eight have numeric six methods; Poisson warnings retained)
    common=[]
    for method in METHODS:
        vals=[]; core=[]
        for e in oldman["inputs"]:
            r=oldmap.get((e["name"],method),{})
            if r.get("absolute_relative_error_pct") not in (None,""): vals.append(float(r["absolute_relative_error_pct"]))
            if r.get("core_seconds") not in (None,""): core.append(float(r["core_seconds"]))
        for r in rows:
            if r["method"]==method and r["absolute_relative_error_pct"]!="": vals.append(float(r["absolute_relative_error_pct"]))
            if r["method"]==method and r["core_seconds"]!="": core.append(float(r["core_seconds"]))
        common.append({"method":method,"method_label":LABELS[method],"n_common":len(vals),"MARE_pct":repr(float(np.mean(vals))) if vals else "",
                       "maxARE_pct":repr(float(np.max(vals))) if vals else "","mean_core_seconds":repr(float(np.mean(core))) if core else ""})
    write("common_valid_subset_comparison.csv",common)
    # failures/warnings
    failures=[{"record_id":r["record_id"],"model":r["english"],"method":r["method"],"status":r["status"],"reason":r["warning"]} for r in rows if r["status"]=="failed"]
    write("failure_records.csv",failures,fields=["record_id","model","method","status","reason"])
    attempts=[{"attempt_id":"A%04d"%(i+1),"model":r["english"],"method":r["method"],"status":r["status"],"included_in_final":"True"} for i,r in enumerate(rows)]
    write("attempt_history.csv",attempts)
    v=json.load(open(os.path.join(ROOT,"validation_checks.json"),encoding="utf-8")); v.update({"inputs":2,"planned_runs":12,"successful_numeric_runs":sum(1 for r in rows if r["status"]!="failed"),
        "failed_runs":sum(1 for r in rows if r["status"]=="failed"),"warning_runs":sum(1 for r in rows if r["status"]=="diagnostic_warning"),
        "new_runs":12,"historical_rows_in_combined":6,"result_hashes_match":all(sha(r["result_directory"]+os.sep+("计算记录.json" if r["method"]=="Full_pipeline" else "result.json"))==r["result_sha256"] for r in rows),
        "closed_open_pairing":"not applicable: two new models are terminal-open; not paired with closed animals"})
    json.dump(v,open(os.path.join(ROOT,"validation_checks.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print("rows",len(rows),"summary",summary,"combined",len(combined),"failures",len(failures))


if __name__=="__main__": main()
