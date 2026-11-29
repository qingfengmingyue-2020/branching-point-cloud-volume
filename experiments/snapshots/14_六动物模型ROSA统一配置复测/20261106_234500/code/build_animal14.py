# -*- coding: utf-8 -*-
"""Build six-animal ROSA retest tables and eight-model candidate table."""
import os,csv,json,hashlib,numpy as np

ROOT=r"E:\论文实验\14_六动物模型ROSA统一配置复测\20261106_234500"
OLD10=r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
OLD13=r"E:\论文实验\13_复杂开口点云ROSA验证\20261106_231500"
OPEN12=r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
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
 old=list(csv.DictReader(open(os.path.join(OLD10,"run_results.csv"),encoding="utf-8-sig")))
 oldmap={(r["english"],r["method"]):r for r in old}
 rosa={r["english"]:r for r in csv.DictReader(open(os.path.join(ROOT,"rosa_run_results.csv"),encoding="utf-8-sig"))}
 rows=[]
 for e in inputs:
  for m in ["proposed_thickness","no_segmentation","rosa","lbc","lccp"]:
   if m=="rosa":
    d=rosa[e["english"]]; ok=d["status"]=="ok"
    rows.append({"model":e["english"],"method":m,"method_label":LABELS[m],"status":"ok" if ok else "failed_recenter","points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":d["volume"],"signed_relative_error_pct":d["err"],"absolute_relative_error_pct":repr(abs(float(d["err"]))) if ok else "", "parts":d["parts"],"segmentation_seconds":d["seg"],"volume_seconds":d["vol_s"],"core_seconds":d["core"],"record_origin":"new_run_14","source_result":d["result_path"] if ok else "","source_result_sha256":sha(d["result_path"]) if ok else "","time_scope":"MATLAB internal stages + Python mapping; excludes startup/export","error":"" if ok else "rosa_recenter dimension mismatch"})
   else:
    r=oldmap[(e["english"],m)]
    rp=r["raw_result_path"]
    rows.append({"model":e["english"],"method":m,"method_label":LABELS[m],"status":"ok","points":e["point_count"],"reference_volume_m3":e["reference_volume_m3"],"computed_volume_m3":r["computed_volume_m3"],"signed_relative_error_pct":r["signed_relative_error_pct"],"absolute_relative_error_pct":r["absolute_relative_error_pct"],"parts":r["parts"],"segmentation_seconds":r["segmentation_seconds"],"volume_seconds":r["volume_seconds"],"core_seconds":r["core_seconds"],"record_origin":"reused_verified_10","source_result":rp,"source_result_sha256":r["raw_result_sha256"],"time_scope":"historical 10 result; no new split","error":""})
 write("run_results.csv",rows)
 # method summary
 summary=[]
 for m in ["proposed_thickness","no_segmentation","rosa","lbc","lccp"]:
  rr=[r for r in rows if r["method"]==m]; vals=[float(r["absolute_relative_error_pct"]) for r in rr if r["status"]=="ok"]
  summary.append({"method":m,"method_label":LABELS[m],"n_expected":6,"n_ok":len(vals),"n_failed":6-len(vals),"MARE_pct":repr(float(np.mean(vals))) if vals else "","maxARE_pct":repr(float(np.max(vals))) if vals else "","bias_pct":repr(float(np.mean([float(r['signed_relative_error_pct']) for r in rr if r['status']=='ok']))) if vals else "","mean_core_seconds":repr(float(np.mean([float(r['core_seconds']) for r in rr if r['status']=='ok']))) if vals else ""})
 write("method_summary.csv",summary)
 # timing
 write("timing_breakdown.csv",[{"model":r["model"],"method":r["method"],"points":r["points"],"parts":r["parts"],"segmentation_seconds":r["segmentation_seconds"],"volume_seconds":r["volume_seconds"],"core_seconds":r["core_seconds"],"origin":r["record_origin"],"scope":r["time_scope"],"status":r["status"]} for r in rows])
 # old/new ROSA
 oldrosa={(r["english"],r["method"]):r for r in old}
 on=[]
 for e in inputs:
  o=oldrosa[(e["english"],"rosa")]; n=rosa[e["english"]]
  on.append({"model":e["english"],"old_config":"0.06m/1500/normal0.12","old_status":o["status"],"old_ARE_pct":o["absolute_relative_error_pct"] if o["status"]=="ok" else "","old_parts":o["parts"] if o["status"]=="ok" else "","old_core_s":o["core_seconds"] if o["status"]=="ok" else "","new_config":"0.05m/3500/normal0.10","new_status":n["status"],"new_ARE_pct":repr(abs(float(n["err"]))) if n["status"]=="ok" else "","new_parts":n["parts"] if n["status"]=="ok" else "","new_core_s":n["core"] if n["status"]=="ok" else ""})
 write("old_new_rosa_comparison.csv",on)
 # preprocessing comparison
 write("preprocessing_comparison.csv",[{"experiment":"old_10","voxel_m":0.06,"cap":1500,"normal_radius_m":0.12,"normal_max_nn":30,"orient_k":20,"limit_method":"uniform linspace after voxel","success_count":2,"fail_count":4},{"experiment":"new_14","voxel_m":0.05,"cap":3500,"normal_radius_m":0.10,"normal_max_nn":30,"orient_k":20,"limit_method":"uniform linspace after voxel","success_count":3,"fail_count":3}])
 # parts
 parts=[]
 for e in inputs:
  row={"Model":e["english"]}
  for m in ["proposed_thickness","no_segmentation","rosa","lbc","lccp"]:
   rr=next(x for x in rows if x["model"]==e["english"] and x["method"]==m); row[LABELS[m]]=rr["parts"] if rr["status"]=="ok" else "Failed"
  parts.append(row)
 write("parts_comparison.csv",parts)
 # eight model comparison (closed new ROSA + old other; open from 12/13)
 openrows=list(csv.DictReader(open(os.path.join(OPEN12,"run_results.csv"),encoding="utf-8-sig")))
 openrosa={r["english"]:r for r in csv.DictReader(open(os.path.join(OLD13,"rosa_run_results.csv"),encoding="utf-8-sig"))}
 eight=[]
 for e in inputs:
  row={"group":"closed_animal","Model":e["english"],"Input":"Closed"}
  for m in ["proposed_thickness","no_segmentation","rosa","lbc","lccp"]:
   rr=next(x for x in rows if x["model"]==e["english"] and x["method"]==m)
   row[LABELS[m]+"_ARE_pct"]=f"{float(rr['absolute_relative_error_pct']):.4f}" if rr["status"]=="ok" else "Failed"
   row[LABELS[m]+"_core_s"]=f"{float(rr['core_seconds']):.2f}" if rr["status"]=="ok" else ""
   row[LABELS[m]+"_parts"]=rr["parts"] if rr["status"]=="ok" else "Failed"; row[LABELS[m]+"_origin"]=rr["record_origin"]
  eight.append(row)
 for e in [x for x in openrows if x["method"]=="proposed_thickness"] if False else []: pass
 # open models from 12 + ROSA 13
 for i,e in enumerate([{"english":"Five-branch biomorphic model","model":"Five-branch biomorphic model"},{"english":"Curved trunk with six side branches","model":"Curved trunk with six side branches"}]):
  row={"group":"terminal_open","Model":e["english"],"Input":"Terminal-open"}
  for m in ["proposed_thickness","no_segmentation","lbc","lccp"]:
   rr=next(x for x in openrows if x["model"]==e["model"] and x["method"]==m)
   row[LABELS[m]+"_ARE_pct"]=f"{float(rr['absolute_relative_error_pct']):.4f}"; row[LABELS[m]+"_core_s"]=f"{float(rr['core_seconds']):.2f}"; row[LABELS[m]+"_parts"]=rr["parts"]; row[LABELS[m]+"_origin"]="reused_verified_12"
  rr=openrosa[e["english"]]; row["ROSA-guided_ARE_pct"]=f"{abs(float(rr['err'])):.4f}";row["ROSA-guided_core_s"]=f"{float(rr['core']):.2f}";row["ROSA-guided_parts"]=rr["parts"];row["ROSA-guided_origin"]="reused_verified_13"
  eight.append(row)
 write("eight_model_comparison.csv",eight)
 # failure/attempt
 fail=[{"record_id":"R%04d"%(i+1),"model":r["model"],"method":r["method"],"status":r["status"],"reason":r["error"]} for i,r in enumerate(rows) if r["status"]!="ok"]
 write("failure_records.csv",fail,fields=["record_id","model","method","status","reason"])
 write("attempt_history.csv",[{"attempt_id":"A%04d"%(i+1),"model":r["model"],"method":r["method"],"status":r["status"],"origin":r["record_origin"],"included_in_final":"True" if r["status"]=="ok" else "False"} for i,r in enumerate(rows)])
 print("rows",len(rows),"eight",len(eight),"fail",len(fail))


if __name__=="__main__": main()
