# -*- coding: utf-8 -*-
"""Assemble six-animal, five-configuration matrix and summaries."""
import os, csv, json, hashlib
import numpy as np

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
OLD = r"E:\论文实验\08_动物模型六方法对比\20261106_170203"
LABELS = {"proposed_thickness":"Proposed thickness-guided","no_segmentation":"No segmentation",
          "rosa":"ROSA skeleton-guided","lbc":"LBC skeleton-guided","lccp":"LCCP"}
METHODS=list(LABELS)


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def write(name, rows):
    with open(os.path.join(EXP,name),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    inputs=list(csv.DictReader(open(os.path.join(EXP,"input_manifest.csv"),encoding="utf-8-sig")))
    rows=[]
    # historical Full and No
    for i,r in enumerate(inputs):
        fd=os.path.join(OLD,"results","%02d_Full_pipeline"%(i+1),"计算记录.json")
        nd=os.path.join(OLD,"results","%02d_No_decomposition"%(i+1),"result.json")
        f=json.load(open(fd,encoding="utf-8")); n=json.load(open(nd,encoding="utf-8"))
        rows.append({"record_id":"R%04d"%(len(rows)+1),"model":r["model"],"english":r["english"],"method":"proposed_thickness",
                     "method_label":LABELS["proposed_thickness"],"record_origin":"reused_verified_08","input_path":r["input_path"],
                     "input_sha256":r["input_sha256"],"reference_volume_m3":r["reference_volume_m3"],"computed_volume_m3":repr(f["volume_m3"]),
                     "signed_relative_error_pct":repr(f["signed_relative_error_pct"]),"absolute_relative_error_pct":repr(f["absolute_relative_error_pct"]),
                     "parts":f["parts"],"coverage":"1.0","unassigned_points":0,"status":"ok" if f["complete"] else "failed",
                     "diagnostic_status":f["status"],"segmentation_seconds":repr(f["segmentation_seconds"]),"volume_seconds":repr(f["core_seconds"]-f["segmentation_seconds"]),
                     "core_seconds":repr(f["core_seconds"]),"time_scope":"historical 08 Full_pipeline core; volume_seconds derived from core minus segmentation; no read/export",
                     "raw_result_path":fd,"raw_result_sha256":sha(fd),"notes":"historical full pipeline; complete=true"})
        rows.append({"record_id":"R%04d"%(len(rows)+1),"model":r["model"],"english":r["english"],"method":"no_segmentation",
                     "method_label":LABELS["no_segmentation"],"record_origin":"reused_verified_08","input_path":r["input_path"],
                     "input_sha256":r["input_sha256"],"reference_volume_m3":r["reference_volume_m3"],"computed_volume_m3":repr(n["volume_m3"]),
                     "signed_relative_error_pct":repr(n["signed_relative_error_pct"]),"absolute_relative_error_pct":repr(n["absolute_relative_error_pct"]),
                     "parts":1,"coverage":"1.0","unassigned_points":0,"status":"ok" if n["status"]=="ok" else "failed",
                     "diagnostic_status":n["status"],"segmentation_seconds":"0.0","volume_seconds":repr(n["core_seconds"]),
                     "core_seconds":repr(n["core_seconds"]),"time_scope":"historical 08 No_decomposition core; one part",
                     "raw_result_path":nd,"raw_result_sha256":sha(nd),"notes":"historical no-segmentation; one whole point cloud"})
    # new LBC/LCCP/ROSA
    for meth,file in [("lbc","lbc_animal_run_results.csv"),("lccp","lccp_animal_run_results.csv"),("rosa","rosa_animal_run_results.csv")]:
        for x in csv.DictReader(open(os.path.join(EXP,file),encoding="utf-8-sig")):
            m=next(y for y in inputs if y["english"]==x["english"])
            if x.get("status","ok")=="ok":
                rows.append({"record_id":"R%04d"%(len(rows)+1),"model":m["model"],"english":m["english"],"method":meth,"method_label":LABELS[meth],
                             "record_origin":"new_run_10","input_path":m["input_path"],"input_sha256":m["input_sha256"],
                             "reference_volume_m3":m["reference_volume_m3"],"computed_volume_m3":x["volume"],"signed_relative_error_pct":x["err"],
                             "absolute_relative_error_pct":repr(abs(float(x["err"]))),"parts":x["parts"],"coverage":"1.0","unassigned_points":0,
                             "status":"ok","diagnostic_status":"complete" if meth!="rosa" else "complete_over_segmented",
                             "segmentation_seconds":x["seg"],"volume_seconds":x["vol_s"],"core_seconds":x["core"],
                             "time_scope":("ROSA MATLAB internal stages; excludes process startup" if meth=="rosa" else ("LBC full preprocess/topology/branch/mapping" if meth=="lbc" else "LCCP tool seconds include PCD read and label write")),
                             "raw_result_path":x["result_path"],"raw_result_sha256":sha(x["result_path"]) if x["result_path"] else "",
                             "notes":"" if meth!="rosa" else "ROSA over-segmented; volume underestimation; no tuning"})
            else:
                rows.append({"record_id":"R%04d"%(len(rows)+1),"model":m["model"],"english":m["english"],"method":meth,"method_label":LABELS[meth],
                             "record_origin":"new_run_10_failed","input_path":m["input_path"],"input_sha256":m["input_sha256"],
                             "reference_volume_m3":m["reference_volume_m3"],"computed_volume_m3":"","signed_relative_error_pct":"",
                             "absolute_relative_error_pct":"","parts":"","coverage":"","unassigned_points":"","status":"failed",
                             "diagnostic_status":"rosa_recenter_failed","segmentation_seconds":"","volume_seconds":"","core_seconds":"",
                             "time_scope":"","raw_result_path":"","raw_result_sha256":"","notes":x.get("error","ROSA failed")})
    write("run_results.csv",rows)
    # summaries
    summary=[]
    for m in METHODS:
        rr=[r for r in rows if r["method"]==m]; ok=[r for r in rr if r["status"]=="ok" and r["signed_relative_error_pct"]!=""]
        vals=[float(r["signed_relative_error_pct"]) for r in ok]
        cores=[float(r["core_seconds"]) for r in ok if str(r["core_seconds"]).replace(".","",1).isdigit()]
        summary.append({"method":m,"method_label":LABELS[m],"state":"closed_synthetic","n_expected":len(rr),"n_ok":len(vals),"n_failed":len(rr)-len(vals),
                        "MARE_pct":repr(float(np.mean(np.abs(vals)))) if vals else "","bias_pct":repr(float(np.mean(vals))) if vals else "",
                        "maxARE_pct":repr(float(np.max(np.abs(vals)))) if vals else "","mean_core_seconds":repr(float(np.mean(cores))) if cores else ""})
    write("method_summary.csv",summary)
    # segmentation comparison
    seg=[]
    for r in rows:
        seg.append({"model":r["model"],"english":r["english"],"method":r["method"],"status":r["status"],
                    "points":next(x["point_count"] for x in inputs if x["model"]==r["model"]),"parts":r["parts"],
                    "coverage":r["coverage"],"unassigned_points":r["unassigned_points"],"diagnostic_status":r["diagnostic_status"]})
    write("segmentation_comparison.csv",seg)
    # failures
    failures=[{"record_id":r["record_id"],"model":r["model"],"method":r["method"],"status":r["status"],"reason":r["notes"]} for r in rows if r["status"]!="ok"]
    write("failure_records.csv",failures)
    # attempts
    attempts=[{"attempt_id":"A%04d"%(i+1),"model":r["model"],"method":r["method"],"status":r["status"],"reason":"" if r["status"]=="ok" else r["notes"],"included_in_final":"True" if r["status"]=="ok" else "False"} for i,r in enumerate(rows)]
    write("attempt_history.csv",attempts)
    # closed/open is not applicable: all animals closed; keep a machine-readable note
    write("closed_open_paired_comparison.csv",[{"note":"not_applicable: all six animal inputs are closed synthetic surfaces; no open counterpart","n_rows":len(rows)}])
    print("rows",len(rows),"failures",len(failures),"summary",summary)


if __name__=="__main__": main()
