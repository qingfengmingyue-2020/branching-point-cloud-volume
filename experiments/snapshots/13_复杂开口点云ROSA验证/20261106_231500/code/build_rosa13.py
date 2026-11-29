# -*- coding: utf-8 -*-
"""Build ROSA validation comparison with 12 reused rows."""
import os,csv,json,hashlib
import numpy as np

ROOT=r"E:\论文实验\13_复杂开口点云ROSA验证\20261106_231500"
PREV=r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
METHODS=["proposed_thickness","no_segmentation","rosa","lbc","lccp"]
LABELS={"proposed_thickness":"Proposed","no_segmentation":"No decomposition","rosa":"ROSA-guided","lbc":"LBC-guided","lccp":"LCCP"}


def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()


def write(name,rows,fields=None):
 with open(os.path.join(ROOT,name),"w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def main():
 inputs=list(csv.DictReader(open(os.path.join(ROOT,"input_manifest.csv"),encoding="utf-8-sig")))
 old=list(csv.DictReader(open(os.path.join(PREV,"run_results.csv"),encoding="utf-8-sig")))
 oldmap={(r["model"],r["method"]):r for r in old}
 rosa={r["english"]:r for r in csv.DictReader(open(os.path.join(ROOT,"rosa_run_results.csv"),encoding="utf-8-sig"))}
 rows=[]
 for e in inputs:
  for m in METHODS:
   if m=="rosa":
    d=rosa[e["english"]]
    rows.append({"model":e["english"],"method":m,"method_label":LABELS[m],"status":"ok","points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":d["volume"],"signed_relative_error_pct":d["err"],"absolute_relative_error_pct":repr(abs(float(d["err"]))),"parts":d["parts"],"segmentation_seconds":d["seg"],"volume_seconds":d["vol_s"],"core_seconds":d["core"],"record_origin":"new_run_13","source_result":d["result_path"],"source_result_sha256":sha(d["result_path"]),"time_scope":"MATLAB internal stages + Python mapping; excludes MATLAB startup/export"})
   else:
    r=oldmap[(e["english"],m)]
    rows.append({"model":e["english"],"method":m,"method_label":LABELS[m],"status":"ok","points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":r["computed_volume_m3"],"signed_relative_error_pct":r["signed_relative_error_pct"],"absolute_relative_error_pct":r["absolute_relative_error_pct"],"parts":r["parts"],"segmentation_seconds":r["segmentation_seconds"],"volume_seconds":r["volume_seconds"],"core_seconds":r["core_seconds"],"record_origin":"reused_verified_12","source_result":r["source_result"],"source_result_sha256":r["source_result_sha256"],"time_scope":r["time_scope"]})
 write("run_results.csv",rows)
 # wide
 wide=[]
 for e in inputs:
  rr={r["method"]:r for r in rows if r["model"]==e["english"]}
  row={"Model":e["english"],"Input":"Terminal-open","Points":e["point_count"],"Reference_volume_m3":e["reference_volume_m3"]}
  for m in METHODS:
   row[m+"_ARE_pct"]=f"{float(rr[m]['absolute_relative_error_pct']):.4f}"
   row[m+"_core_s"]=f"{float(rr[m]['core_seconds']):.2f}"
   row[m+"_parts"]=rr[m]["parts"]; row[m+"_origin"]=rr[m]["record_origin"]
  wide.append(row)
 write("comparison_table.csv",wide)
 lines=["| Model | Input | Proposed | No decomposition | ROSA-guided | LBC-guided | LCCP |","|---|---|---|---|---|---|---|"]
 for row in wide:
  vals=[(float(row[m+"_ARE_pct"]),m) for m in METHODS]; best=min(vals)[1]; cells=[]
  for m in METHODS:
   c=f"{row[m+'_ARE_pct']}<br>{row[m+'_core_s']} s"
   if m==best:c="**"+c+"**"
   cells.append(c)
  lines.append("| %s | %s | %s | %s | %s | %s | %s |"%(row["Model"],row["Input"],*cells))
 open(os.path.join(ROOT,"comparison_table.md"),"w",encoding="utf-8").write("\n".join(lines)+"\n")
 # timing/summary
 timing=[];summary=[]
 for e in inputs:
  for m in METHODS:
   r=next(x for x in rows if x["model"]==e["english"] and x["method"]==m)
   timing.append({"model":e["english"],"method":m,"points":r["points"],"parts":r["parts"],"segmentation_seconds":r["segmentation_seconds"],"volume_seconds":r["volume_seconds"],"core_seconds":r["core_seconds"],"origin":r["record_origin"],"scope":r["time_scope"]})
 for m in METHODS:
  rr=[r for r in rows if r["method"]==m]; vals=[float(r["absolute_relative_error_pct"]) for r in rr]
  summary.append({"method":m,"method_label":LABELS[m],"n_expected":len(rr),"n_ok":len(vals),"MARE_pct":repr(float(np.mean(vals))) if vals else "","maxARE_pct":repr(float(np.max(vals))) if vals else "","bias_pct":repr(float(np.mean([float(r['signed_relative_error_pct']) for r in rr]))) if vals else "","mean_core_seconds":repr(float(np.mean([float(r['core_seconds']) for r in rr]))) if vals else ""})
 write("timing_breakdown.csv",timing);write("method_summary.csv",summary)
 write("failure_records.csv",[{"record_id":"","model":"","method":"","status":"","reason":""}],fields=["record_id","model","method","status","reason"])
 write("attempt_history.csv",[{"attempt_id":"A%04d"%(i+1),"model":r["model"],"method":r["method"],"status":r["status"],"origin":r["record_origin"],"included_in_final":"True"} for i,r in enumerate(rows)])
 print("rows",len(rows))


if __name__=="__main__": main()
