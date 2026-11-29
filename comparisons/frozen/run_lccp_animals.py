# -*- coding: utf-8 -*-
"""Export LCCP labels for six animal models with the frozen volume program."""
import os, csv, json
import numpy as np
import open3d as o3d
from animal_common import export

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
WORK = r"D:\animal10_work"


def main():
    rows=list(csv.DictReader(open(os.path.join(EXP,"input_manifest.csv"),encoding="utf-8-sig")))
    out=[]
    for r in rows:
        name=r["english"]; full=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(float)
        lab=np.fromfile(os.path.join(WORK,"labels",name+".bin"),dtype=np.int32).astype(np.int64)
        if len(lab)!=len(full): raise RuntimeError("label length "+name)
        if lab.min()<0: raise RuntimeError("unassigned LCCP "+name)
        summary={}
        for line in open(os.path.join(WORK,"labels",name+".txt"),encoding="utf-8"):
            if "=" in line:
                k,v=line.strip().split("=",1); summary[k]=v
        seg=float(summary.get("seconds",0.0))
        det,rp=export("lccp",r,full,lab,seg,None,extra={"tool_seconds":seg,"time_scope":"tool-reported seconds includes PCD read and label write; not directly comparable to ROSA/LBC segmentation timing","lccp_params":{"voxel":0.02,"seed":0.10,"normal_radius":0.03,"min_size":100,"concavity_deg":10,"k_factor":1,"color_importance":0.0},"lccp_summary":summary})
        out.append({"english":name,"volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":seg,"vol_s":det["volume_seconds"],"core":det["core_seconds"],"result_path":rp})
        print(name,"parts",det["parts"],"err",det["signed_relative_error_pct"],flush=True)
    with open(os.path.join(EXP,"lccp_animal_run_results.csv"),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__=="__main__": main()
