# -*- coding: utf-8 -*-
"""Assemble four-config open-model comparison with verified reuse and new LBC/LCCP."""
import os, csv, json, hashlib
import numpy as np

ROOT=r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
OLD=r"E:\论文实验\11_复杂分支开口点云六方法对比\20261106_222500"
METHODS=["proposed_thickness","no_segmentation","lbc","lccp"]
LABELS={"proposed_thickness":"Proposed","no_segmentation":"No decomposition","lbc":"LBC-guided","lccp":"LCCP"}


def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()


def write(name,rows,fields=None):
 with open(os.path.join(ROOT,name),"w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
 inputs=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
 old=list(csv.DictReader(open(os.path.join(OLD,"run_results.csv"),encoding="utf-8-sig")))
 oldmap={(r["english"],r["method"]):r for r in old}
 rows=[]
 for e in inputs:
  for method in METHODS:
   if method in ("proposed_thickness","no_segmentation"):
    om="Full_pipeline" if method=="proposed_thickness" else "No_decomposition"
    r=oldmap[(e["english"],om)]
    rows.append({"model":e["english"],"method":method,"method_label":LABELS[method],"status":"ok" if r["status"]!="failed" else "failed",
      "points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":r["computed_volume_m3"],
      "signed_relative_error_pct":r["signed_relative_error_pct"],"absolute_relative_error_pct":r["absolute_relative_error_pct"],
      "parts":r.get("parts",""),"segmentation_seconds":"0.0" if method=="no_segmentation" else "",
      "volume_seconds":"","core_seconds":r["core_seconds"],"record_origin":"reused_verified_11",
      "source_result":os.path.join(OLD,"results",f"{inputs.index(e)+1:02d}_{om}"),"source_result_sha256":r["result_sha256"],
      "time_scope":"historical 11 result; no new segmentation time split for Proposed" if method=="proposed_thickness" else "historical 11 No_decomposition core; no segmentation"})
   else:
    p=os.path.join(ROOT,"segmentations",method,e["english"],"result.json"); d=json.load(open(p,encoding="utf-8"))
    rows.append({"model":e["english"],"method":method,"method_label":LABELS[method],"status":"ok","points":e["point_count"],
      "reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":repr(d["computed_volume_m3"]),
      "signed_relative_error_pct":repr(d["signed_relative_error_pct"]),"absolute_relative_error_pct":repr(abs(d["signed_relative_error_pct"])),
      "parts":d["parts"],"segmentation_seconds":repr(d["segmentation_seconds"]),"volume_seconds":repr(d["volume_seconds"]),
      "core_seconds":repr(d["core_seconds"]),"record_origin":"new_run_12","source_result":p,"source_result_sha256":sha(p),
      "time_scope":"LBC full preprocess/skeleton/topology/branch/mapping" if method=="lbc" else "LCCP tool seconds include PCD read and label write"})
 write("run_results.csv",rows)
 # comparison wide
 wide=[]
 for e in inputs:
  rr={r["method"]:r for r in rows if r["model"]==e["english"]}
  row={"Model":e["english"],"Input":"Terminal-open","Points":e["point_count"],"Reference_volume_m3":e["reference_volume_m3"]}
  for m in METHODS:
   row[m+"_ARE_pct"]=f"{float(rr[m]['absolute_relative_error_pct']):.4f}" if rr[m]['absolute_relative_error_pct'] not in ("",None) else "Failed"
   row[m+"_core_s"]=f"{float(rr[m]['core_seconds']):.2f}" if rr[m]['core_seconds'] not in ("",None) else ""
   row[m+"_parts"]=rr[m].get("parts","")
   row[m+"_origin"]=rr[m]["record_origin"]
  wide.append(row)
 write("comparison_table.csv",wide)
 # markdown table with two lines per cell; bold min valid
 lines=["| Model | Input | Proposed | No decomposition | LBC-guided | LCCP |","|---|---|---|---|---|---|"]
 for row in wide:
  cells=[]
  valid=[]
  for m in METHODS:
   if row[m+"_ARE_pct"]=="Failed": cells.append("Failed"); continue
   valid.append((float(row[m+"_ARE_pct"]),m))
   cells.append(f"{row[m+'_ARE_pct']}<br>{row[m+'_core_s']} s")
  best=min(valid)[1] if valid else None
  for m in METHODS:
   if row[m+"_ARE_pct"]!="Failed" and m==best:
    cells[METHODS.index(m)]="**"+cells[METHODS.index(m)]+"**"
  lines.append("| %s | %s | %s | %s | %s | %s |"%(row["Model"],row["Input"],*cells))
 open(os.path.join(ROOT,"comparison_table.md"),"w",encoding="utf-8").write("\n".join(lines)+"\n")
 # timing and summary
 timing=[]; summary=[]
 for e in inputs:
  for m in METHODS:
   r=next(x for x in rows if x["model"]==e["english"] and x["method"]==m)
   timing.append({"model":e["english"],"method":m,"points":r["points"],"parts":r["parts"],"segmentation_seconds":r["segmentation_seconds"],"volume_seconds":r["volume_seconds"],"core_seconds":r["core_seconds"],"origin":r["record_origin"],"scope":r["time_scope"]})
 for m in METHODS:
  rr=[r for r in rows if r["method"]==m]; vals=[float(r["absolute_relative_error_pct"]) for r in rr if r["absolute_relative_error_pct"] not in ("",None)]
  summary.append({"method":m,"method_label":LABELS[m],"n_expected":len(rr),"n_ok":len(vals),"MARE_pct":repr(float(np.mean(vals))) if vals else "","maxARE_pct":repr(float(np.max(vals))) if vals else "","bias_pct":repr(float(np.mean([float(r['signed_relative_error_pct']) for r in rr]))) if vals else "","mean_core_seconds":repr(float(np.mean([float(r['core_seconds']) for r in rr]))) if all(r['core_seconds'] not in ('',None) for r in rr) else ""})
 write("timing_breakdown.csv",timing); write("method_summary.csv",summary)
 # failures/attempts
 write("failure_records.csv",[{"record_id":"","model":"","method":"","status":"","reason":""}],fields=["record_id","model","method","status","reason"])
 write("attempt_history.csv",[{"attempt_id":"A%04d"%(i+1),"model":r["model"],"method":r["method"],"status":r["status"],"origin":r["record_origin"],"included_in_final":"True"} for i,r in enumerate(rows)])
 print("rows",len(rows),wide)


if __name__=="__main__": main()
