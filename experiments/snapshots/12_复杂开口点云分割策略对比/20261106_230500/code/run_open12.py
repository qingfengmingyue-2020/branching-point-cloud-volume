# -*- coding: utf-8 -*-
"""Run LBC and LCCP on the two complex terminal-open point clouds."""
import os, csv, json, time, hashlib, shutil, subprocess
import numpy as np
import open3d as o3d
import networkx as nx
from pc_skeletor import LBC
import animal_common as ac

EXP = r"E:\论文实验\12_复杂开口点云分割策略对比\20261106_230500"
WORK = r"D:\open12_work"
TOOL = r"G:\deepseek做多分支点云体积计算\segmentation_tools\x64\Release\segment_tool.exe"
os.makedirs(WORK, exist_ok=True)
ac.EXP = EXP


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def write_ply(obj,final,kind):
    tmp=os.path.join(WORK,hashlib.sha1(final.encode()).hexdigest()[:12]+".ply")
    ok=o3d.io.write_line_set(tmp,obj,write_ascii=False) if kind=="line" else o3d.io.write_point_cloud(tmp,obj,write_ascii=False,compressed=False)
    if not ok: raise RuntimeError("ply "+final)
    os.makedirs(os.path.dirname(final),exist_ok=True); shutil.copy2(tmp,final)


def main():
    rows=list(csv.DictReader(open(os.path.join(EXP,"input_manifest.csv"),encoding="utf-8-sig")))
    out=[]
    for r in rows:
        name=r["english"]; pts=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(float)
        print("LBC",name,flush=True)
        st=time.perf_counter(); down=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(0.05)
        log=open(os.path.join(EXP,"logs","lbc_"+name+".log"),"w",encoding="utf-8")
        import contextlib
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            lbc=LBC(point_cloud=down,down_sample=-1,debug=False,verbose=False); lbc.extract_skeleton(); lbc.extract_topology()
        G=lbc.topology_graph
        labels,paths,pos=ac.labels_from_graph(pts,G,sample_step=0.01)
        seg=time.perf_counter()-st
        base=os.path.join(EXP,"segmentations","lbc",name); os.makedirs(base,exist_ok=True)
        write_ply(lbc.contracted_point_cloud,os.path.join(base,"contracted.ply"),"point")
        write_ply(lbc.skeleton,os.path.join(base,"skeleton.ply"),"point")
        write_ply(lbc.topology,os.path.join(base,"topology.ply"),"line")
        nx.write_gpickle(G,os.path.join(base,"topology_graph.gpickle"))
        det,rp=ac.export("lbc",{**r,"reference_volume_m3":float(r["reference_volume_m3"]),"point_count":int(r["point_count"])},pts,labels,seg,G,
                         extra={"lbc_input_points":len(down.points),"lbc_filtered_points":len(lbc.pcd.points),"downsample_voxel_m":0.05,"contraction_default":True})
        out.append({"english":name,"method":"lbc","volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":seg,"vol_s":det["volume_seconds"],"core":det["core_seconds"],"result_path":rp,"nodes":G.number_of_nodes(),"edges":G.number_of_edges()})
        print("LBC_DONE",name,det["parts"],det["signed_relative_error_pct"],flush=True)
        # LCCP
        print("LCCP",name,flush=True)
        stage=os.path.join(WORK,hashlib.sha1((name+"lccp").encode()).hexdigest()[:12]+".pcd"); shutil.copy2(r["input_path"],stage)
        labp=os.path.join(WORK,hashlib.sha1((name+"lccplab").encode()).hexdigest()[:12]+".bin"); sump=os.path.join(WORK,hashlib.sha1((name+"lccpsum").encode()).hexdigest()[:12]+".txt")
        env=os.environ.copy(); env["PATH"]=r"D:\PCL\PCL 1.12.1\bin;D:\PCL\PCL 1.12.1\3rdParty\VTK\bin;"+env.get("PATH","")
        st=time.perf_counter(); proc=subprocess.run([TOOL,stage,"lccp",labp,sump,"0.02","0.10","0.03","100"],env=env,capture_output=True,text=True,encoding="utf-8",errors="replace"); wall=time.perf_counter()-st
        open(os.path.join(EXP,"logs","lccp_"+name+".log"),"w",encoding="utf-8").write((proc.stdout or "")+"\n"+(proc.stderr or ""))
        if proc.returncode!=0: raise RuntimeError("LCCP failed "+str(proc.returncode))
        labels=np.fromfile(labp,dtype=np.int32).astype(np.int64)
        if len(labels)!=len(pts): raise RuntimeError("LCCP label length")
        if labels.min()<0: raise RuntimeError("LCCP unassigned")
        summary={}
        for line in open(sump,encoding="utf-8"):
            if "=" in line: k,v=line.strip().split("=",1); summary[k]=v
        toolsec=float(summary.get("seconds",wall))
        det,rp=ac.export("lccp",{**r,"reference_volume_m3":float(r["reference_volume_m3"]),"point_count":int(r["point_count"])},pts,labels,toolsec,None,
                         extra={"lccp_params":{"voxel":0.02,"seed":0.10,"normal_radius":0.03,"min_size":100,"concavity_deg":10,"k_factor":1,"color_importance":0.0},"tool_seconds":toolsec,"time_scope":"tool-reported seconds includes PCD read and label write"})
        out.append({"english":name,"method":"lccp","volume":det["computed_volume_m3"],"err":det["signed_relative_error_pct"],"parts":det["parts"],"seg":toolsec,"vol_s":det["volume_seconds"],"core":det["core_seconds"],"result_path":rp,"nodes":0,"edges":0})
        print("LCCP_DONE",name,det["parts"],det["signed_relative_error_pct"],flush=True)
    with open(os.path.join(EXP,"new_run_results.csv"),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__=="__main__": main()
