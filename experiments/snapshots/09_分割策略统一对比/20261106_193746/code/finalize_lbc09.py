# -*- coding: utf-8 -*-
"""Finalize LBC artifacts: re-run frozen volume with layer/global-index export; build CSV tables."""
import os, csv, json, time, pickle, hashlib, importlib.util
import numpy as np
import open3d as o3d
import networkx as nx

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
OLD = r"E:\论文实验\09_分割策略统一对比\20261106_175603"
P05 = r"E:\论文实验\05_规则多分支完整流程\20261106_151914\code\program_v5_closure.py"


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def branch_paths(G):
    terminals=[n for n in G.nodes if G.degree(n)!=2]; used=set(); paths=[]
    for start in sorted(terminals):
        for nbr in G.neighbors(start):
            e=tuple(sorted((start,nbr)))
            if e in used: continue
            path=[start,nbr]; used.add(e); prev,cur=start,nbr
            while cur not in terminals:
                nxt=[x for x in G.neighbors(cur) if x!=prev]
                if not nxt: break
                nxt=nxt[0]; e2=tuple(sorted((cur,nxt)))
                if e2 in used: break
                used.add(e2); path.append(nxt); prev,cur=cur,nxt
            paths.append(path)
    for e in G.edges:
        if tuple(sorted(e)) not in used:
            paths.append([e[0],e[1]]); used.add(tuple(sorted(e)))
    return paths


def main():
    spec=importlib.util.spec_from_file_location("P",P05); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    for k,v in {"THICKNESS":0.02,"D_SHORT":0.005,"TOP_BAND_WIDTH":0.01,"AREA_METHOD":"component_radial_fit",
                "GUARD_OPEN_COMPONENTS":True,"ANGULAR_BINS":180,"MIN_SLICE_POINTS":12,"MIN_REGION_FRACTION":0.004,
                "EXPAND_SPARSE_INTERIOR":True,"FIT_MIN_POINTS":8,"FIT_MAX_REL_RESIDUAL":0.03}.items(): setattr(P,k,v)
    P.ENABLE_SURFACE_CLOSURE_GATE=False; P.OPEN_VIEWER=False; P.SAVE_ALL_SLICES=False; P.RADIUS_VALUE=15.0; P.END_LAYERS=2; P.MIN_POINTS_ALPHA=500
    P.validate_parameters(); P.validate_segmentation_parameters()
    rows=list(csv.DictReader(open(os.path.join(OLD,"input_manifest.csv"),encoding="utf-8-sig",errors="replace")))
    run_rows=[]; layer_rows=[]; node_rows=[]; edge_rows=[]; branch_rows=[]
    for i,r in enumerate(rows):
        case=r["model"]; base=os.path.join(EXP,"segmentations","lbc",case)
        old=json.load(open(os.path.join(base,"result.json"),encoding="utf-8"))
        full=np.asarray(o3d.io.read_point_cloud(r["input_path"]).points).astype(np.float64)
        labels=np.load(os.path.join(base,"labels.npy"))
        if len(labels)!=len(full): raise RuntimeError("label length")
        parts={j:np.flatnonzero(labels==j) for j in np.unique(labels)}
        total=0.0; vsec=0.0; layers={}; transforms={}
        for j,ids in parts.items():
            st=time.perf_counter(); res=P.calculate_part(full[ids]); vsec+=time.perf_counter()-st
            total += float(res["volume_m3"])
            layers[str(int(j))]=[]; transforms[str(int(j))]=np.asarray(res["transform"]).tolist()
            for li,layer in enumerate(res["layers"]):
                glob=np.asarray(ids)[np.asarray(res["source_indices"][li],dtype=int)].tolist()
                d={k:(v if not isinstance(v,(np.generic,np.ndarray)) else (v.item() if isinstance(v,np.generic) else v.tolist())) for k,v in layer.items()}
                d["source_global_indices"]=glob; d["source_global_count"]=len(glob)
                layers[str(int(j))].append(d); layer_rows.append({"case":case,"part":int(j),"layer":layer.get("layer"),"s_m":layer.get("s_m"),
                    "raw_point_count":layer.get("raw_point_count"),"contour_point_count":layer.get("contour_point_count"),
                    "area_m2":layer.get("area_m2"),"area_route":layer.get("area_route",""),"interval_to_next_m":layer.get("interval_to_next_m"),
                    "interval_volume_m3":layer.get("interval_volume_m3"),"component_count":layer.get("component_count"),
                    "resolved_loops":layer.get("resolved_loops"),"unresolved_points":layer.get("unresolved_points"),
                    "global_source_indices":json.dumps(glob)})
            np.savez_compressed(os.path.join(base,"slices_part_%03d.npz"%int(j)),
                                source_global_indices=np.concatenate([np.asarray(ids)[np.asarray(x,dtype=int)] for x in res["source_indices"]]) if res["source_indices"] else np.array([],dtype=int),
                                layer_offsets=np.cumsum([0]+[len(x) for x in res["source_indices"]]),
                                positions_m=np.asarray(res["positions"]),transform=np.asarray(res["transform"]))
        ref=float(r["reference_volume_m3"]); err=100*(total-ref)/ref
        det=dict(old); det.update({"computed_volume_m3":total,"signed_relative_error_pct":err,"parts":len(parts),
            "volume_seconds":vsec,"core_seconds":float(old["segmentation_seconds"])+vsec,"layers_export":True,
            "global_indices_export":True,"validation_note":"layer arrays and source global indices exported"})
        json.dump(det,open(os.path.join(base,"result.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
        json.dump(layers,open(os.path.join(base,"layers.json"),"w",encoding="utf-8"),ensure_ascii=False)
        with open(os.path.join(base,"part_transform.csv"),"w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f); w.writerow(["part","transform_row","values"])
            for j,M in transforms.items():
                for ri,row in enumerate(M): w.writerow([j,ri,json.dumps(row)])
        run_rows.append({"record_id":"R%04d"%(len(run_rows)+1),"model":case,"family":r["family"],"variant":r["variant"],
            "state":"closed" if r["variant"]=="闭合" else "open","method":"lbc_skeleton_guided","method_label":"LBC skeleton-guided",
            "input_path":r["input_path"],"input_sha256":r["input_sha256"],"reference_volume_m3":r["reference_volume_m3"],
            "computed_volume_m3":repr(total),"signed_relative_error_pct":repr(err),"absolute_relative_error_pct":repr(abs(err)),
            "segmentation_seconds":repr(float(old["segmentation_seconds"])),"volume_seconds":repr(vsec),
            "core_seconds":repr(float(old["segmentation_seconds"])+vsec),"parts":len(parts),"coverage":"1.0","unassigned_points":0,
            "status":"ok","diagnostic_status":"lbc_complete","record_origin":"new_lbc_20261106_193746",
            "raw_result_path":os.path.join(base,"result.json"),"raw_result_sha256":sha(os.path.join(base,"result.json")),
            "notes":"LBC default contraction; topology; nearest-branch labels; full layer/global-index export"})
        G=pickle.load(open(os.path.join(base,"topology_graph.gpickle"),"rb")); pos={n:np.asarray(G.nodes[n]["pos"],dtype=float) for n in G.nodes}
        paths=branch_paths(G)
        for j in G.nodes: node_rows.append({"case":case,"node":int(j),"x":pos[j][0],"y":pos[j][1],"z":pos[j][2],"degree":G.degree(j)})
        for a,b in G.edges: edge_rows.append({"case":case,"u":int(a),"v":int(b)})
        for bi,path in enumerate(paths):
            branch_rows.append({"case":case,"branch":bi,"node_count":len(path),"length_m":float(sum(np.linalg.norm(pos[b]-pos[a]) for a,b in zip(path[:-1],path[1:]))),
                                "assigned_points":int((labels==bi).sum()) if bi in labels else 0})
        print(case,"parts",len(parts),"vol",total,"layers",sum(len(v) for v in layers.values()),flush=True)
    for name,data in [("lbc_run_results.csv",run_rows),("lbc_layers.csv",layer_rows),("lbc_nodes.csv",node_rows),("lbc_edges.csv",edge_rows),("lbc_branches.csv",branch_rows)]:
        with open(os.path.join(EXP,name),"w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print("DONE")


if __name__=="__main__": main()
