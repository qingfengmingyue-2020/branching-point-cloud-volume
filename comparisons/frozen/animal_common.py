# -*- coding: utf-8 -*-
"""Common animal label/volume exporter for ROSA and LBC."""
import os, csv, json, time, hashlib, shutil, importlib.util
import numpy as np
import open3d as o3d
import networkx as nx
from scipy.spatial import cKDTree

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
P05 = r"E:\论文实验\05_规则多分支完整流程\20261106_151914\code\program_v5_closure.py"
TMP = r"D:\animal10_work\pcd_tmp"
os.makedirs(TMP, exist_ok=True)
PAL = np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127],
                [188,189,34],[227,119,194],[140,86,75],[196,156,148],[199,199,199],[31,119,180],[255,187,120]], dtype=np.uint8)


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def branch_paths(G):
    terms=[n for n in G.nodes if G.degree(n)!=2]; used=set(); paths=[]
    for s in sorted(terms):
        for nb in G.neighbors(s):
            e=tuple(sorted((s,nb)))
            if e in used: continue
            p=[s,nb]; used.add(e); prev,cur=s,nb
            while cur not in terms:
                nxt=[x for x in G.neighbors(cur) if x!=prev]
                if not nxt: break
                nxt=nxt[0]; e2=tuple(sorted((cur,nxt)))
                if e2 in used: break
                used.add(e2); p.append(nxt); prev,cur=cur,nxt
            paths.append(p)
    for e in G.edges:
        if tuple(sorted(e)) not in used:
            paths.append([e[0],e[1]]); used.add(tuple(sorted(e)))
    return paths


def labels_from_graph(points, G, sample_step=0.01):
    pos={n:np.asarray(G.nodes[n]["pos"],dtype=float) for n in G.nodes}
    paths=branch_paths(G); samples=[]; sb=[]
    for bi,p in enumerate(paths):
        for a,b in zip(p[:-1],p[1:]):
            p0,p1=pos[a],pos[b]; L=np.linalg.norm(p1-p0); n=max(2,int(L/sample_step)+1)
            for t in np.linspace(0,1,n): samples.append(p0+(p1-p0)*t); sb.append(bi)
    if not samples: raise RuntimeError("empty graph")
    tree=cKDTree(np.asarray(samples)); _,idx=tree.query(points,k=1)
    labels=np.asarray(sb,dtype=np.int64)[idx]
    # merge <6 point branches into nearest other branch; deterministic
    changed=True
    while changed:
        changed=False; counts={int(l):int((labels==l).sum()) for l in np.unique(labels)}
        small=[l for l,c in counts.items() if c<6]
        if small and len(counts)>1:
            l=small[0]; mem=labels==l; others=[x for x in counts if x!=l]
            mask=np.isin(np.asarray(sb),others); sub=np.asarray(samples)[mask]; subb=np.asarray(sb)[mask]
            _,j=cKDTree(sub).query(points[mem]); labels[mem]=subb[j]; changed=True
    uniq=[int(x) for x in np.unique(labels)]; remap={o:i for i,o in enumerate(uniq)}
    labels=np.array([remap[int(x)] for x in labels],dtype=np.int64)
    return labels,paths,pos


def write_pcd(points,colors,final):
    tmp=os.path.join(TMP,hashlib.sha1(final.encode("utf-8")).hexdigest()[:12]+".pcd")
    pc=o3d.geometry.PointCloud(); pc.points=o3d.utility.Vector3dVector(points); pc.colors=o3d.utility.Vector3dVector(colors)
    if not o3d.io.write_point_cloud(tmp,pc,write_ascii=False,compressed=False): raise RuntimeError("pcd write "+final)
    os.makedirs(os.path.dirname(final),exist_ok=True); shutil.copy2(tmp,final)


def get_program():
    spec=importlib.util.spec_from_file_location("p_animal",P05); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    for k,v in {"THICKNESS":0.02,"D_SHORT":0.005,"TOP_BAND_WIDTH":0.01,"AREA_METHOD":"component_radial_fit",
                "GUARD_OPEN_COMPONENTS":True,"ANGULAR_BINS":180,"MIN_SLICE_POINTS":12,"MIN_REGION_FRACTION":0.004,
                "EXPAND_SPARSE_INTERIOR":True,"FIT_MIN_POINTS":8,"FIT_MAX_REL_RESIDUAL":0.03}.items(): setattr(P,k,v)
    P.ENABLE_SURFACE_CLOSURE_GATE=False; P.OPEN_VIEWER=False; P.SAVE_ALL_SLICES=False; P.RADIUS_VALUE=15.0; P.END_LAYERS=2; P.MIN_POINTS_ALPHA=500
    P.validate_parameters(); P.validate_segmentation_parameters()
    return P


def export(method, meta, points, labels, seg_seconds, graph=None, extra=None):
    P=get_program(); base=os.path.join(EXP,"segmentations",method,meta["english"]); os.makedirs(base,exist_ok=True)
    # compact arbitrary upstream label ids (e.g. PCL LCCP labels 5,77,174,372)
    raw_uniq=[int(x) for x in np.unique(labels)]; remap={old:i for i,old in enumerate(raw_uniq)}
    labels=np.array([remap[int(x)] for x in labels],dtype=np.int64)
    np.save(os.path.join(base,"labels.npy"),labels); np.save(os.path.join(base,"original_indices.npy"),np.arange(len(points),dtype=np.int64))
    cols=np.zeros((len(points),3),float); uniq=[int(x) for x in np.unique(labels)]
    for j,l in enumerate(uniq): cols[labels==j]=PAL[j%len(PAL)]/255.0
    write_pcd(points,cols,os.path.join(base,"segmentation_overview.pcd"))
    parts={}; part_info=[]; total=0.0; vol_s=0.0; layers_all={}; transforms={}
    pd=os.path.join(base,"parts"); os.makedirs(pd,exist_ok=True)
    for j,l in enumerate(uniq):
        ids=np.flatnonzero(labels==j); parts[j]=ids
        write_pcd(points[ids],np.tile(cols[ids[0]],(len(ids),1)),os.path.join(pd,"part_%03d.pcd"%j))
        st=time.perf_counter(); res=P.calculate_part(points[ids]); vol_s+=time.perf_counter()-st
        vol=float(res["volume_m3"]); total+=vol; layers_all[str(j)]=[]
        transforms[str(j)]=np.asarray(res["transform"]).tolist()
        for li,layer in enumerate(res["layers"]):
            glob=np.asarray(ids)[np.asarray(res["source_indices"][li],dtype=int)].tolist()
            d=dict(layer); d["source_global_indices"]=glob; d["source_global_count"]=len(glob); layers_all[str(j)].append(d)
        np.savez_compressed(os.path.join(base,"slices_part_%03d.npz"%j),
            source_global_indices=np.concatenate([np.asarray(ids)[np.asarray(x,dtype=int)] for x in res["source_indices"]]) if res["source_indices"] else np.array([],int),
            layer_offsets=np.cumsum([0]+[len(x) for x in res["source_indices"]]),
            positions_m=np.asarray(res["positions"]),transform=np.asarray(res["transform"]))
        part_info.append({"label":j,"point_count":len(ids),"volume_m3":vol,"slice_count":len(res["layers"])})
    ref=float(meta["reference_volume_m3"]); err=100*(total-ref)/ref
    json.dump(layers_all,open(os.path.join(base,"layers.json"),"w",encoding="utf-8"),ensure_ascii=False)
    with open(os.path.join(base,"part_map.csv"),"w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f); w.writerow(["label","part","point_count","color_hex"]); 
        for j,ids in parts.items(): w.writerow([j,"part_%03d"%j,len(ids),"#%02X%02X%02X"%tuple(PAL[j%len(PAL)])])
    det={"method":method,"model":meta["model"],"english":meta["english"],"input_sha256":meta["input_sha256"],
         "reference_volume_m3":ref,"computed_volume_m3":total,"signed_relative_error_pct":err,"absolute_relative_error_pct":abs(err),
         "parts":len(parts),"coverage":1.0,"unassigned_points":0,"segmentation_seconds":seg_seconds,"volume_seconds":vol_s,
         "core_seconds":seg_seconds+vol_s,"parts_meta":part_info,"skeleton_nodes":(graph.number_of_nodes() if graph is not None else None),
         "skeleton_edges":(graph.number_of_edges() if graph is not None else None),"extra":extra or {}}
    rp=os.path.join(base,"result.json"); json.dump(det,open(rp,"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    return det,rp
