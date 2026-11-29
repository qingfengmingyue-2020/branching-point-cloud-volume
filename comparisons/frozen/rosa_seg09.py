# -*- coding: utf-8 -*-
"""Build ROSA skeleton-guided labels and volumes for the eight cases."""
import os, csv, json, time, hashlib, shutil, importlib.util
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
import open3d as o3d

SRC = r"E:\论文实验\09_分割策略统一对比\20261106_175603"
EXP = r"E:\论文实验\09_分割策略统一对比\20261106_181800"
ROSA = r"D:\segmentation_build\rosa_inputs"
CODE = os.path.join(EXP, "code")
P05 = r"E:\论文实验\05_规则多分支完整流程\20261106_151914\code\program_v5_closure.py"
TMP = r"D:\segmentation_build\rosa_pcd_tmp"
os.makedirs(TMP, exist_ok=True)


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def read_xyzrgb(path):
    with open(path,'rb') as f:
        hdr={}
        while True:
            line=f.readline(); s=line.decode('ascii','replace').strip()
            if not s or s.startswith('#'): continue
            p=s.split(); hdr[p[0].upper()]=p[1:]
            if p[0].upper()=='DATA': off=f.tell(); break
    fields=hdr['FIELDS']; sizes=[int(x) for x in hdr['SIZE']]; types=hdr['TYPE']; counts=[int(x) for x in hdr.get('COUNT',['1']*len(fields))]
    n=int(hdr['POINTS'][0]); kind={'F':'f','U':'u','I':'i'}
    dt=np.dtype([(x,'<'+kind[t]+str(sz),(c,)) for x,sz,t,c in zip(fields,sizes,types,counts)])
    with open(path,'rb') as f:
        f.seek(off); a=np.fromfile(f,dt,count=n)
    xyz=np.column_stack([a['x'][:,0],a['y'][:,0],a['z'][:,0]]).astype(np.float64)
    rgb=a['rgb'][:,0].view(np.uint32) if 'rgb' in fields else np.zeros(n,dtype=np.uint32)
    return xyz,rgb


def read_cg(path):
    vertices=[]; edges=[]
    for line in open(path,encoding='ascii',errors='replace'):
        s=line.strip()
        if not s or s.startswith('#'): continue
        p=s.split()
        if p[0]=='v': vertices.append([float(p[1]),float(p[2]),float(p[3])])
        elif p[0]=='e': edges.append((int(p[1])-1,int(p[2])-1))
    return np.array(vertices), edges


def branch_paths(vertices, edges):
    G=nx.Graph(); G.add_nodes_from(range(len(vertices))); G.add_edges_from(edges)
    terminals=sorted([n for n in G.nodes if G.degree(n)!=2])
    used=set(); paths=[]
    for start in terminals:
        for nbr in G.neighbors(start):
            e=tuple(sorted((start,nbr)))
            if e in used: continue
            path=[start,nbr]; used.add(e)
            prev,cur=start,nbr
            while cur not in terminals:
                nxt=[x for x in G.neighbors(cur) if x!=prev]
                if not nxt: break
                nxt=nxt[0]; e2=tuple(sorted((cur,nxt)))
                if e2 in used: break
                used.add(e2); path.append(nxt); prev,cur=cur,nxt
            paths.append(path)
    # remaining cycles
    for e in G.edges:
        if tuple(sorted(e)) not in used:
            path=[e[0],e[1]]; used.add(tuple(sorted(e))); paths.append(path)
    return paths, G


def main():
    import sys
    sys.path.insert(0,os.path.dirname(P05))
    spec=importlib.util.spec_from_file_location("p1818",P05); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    params={"WORKING_VOXEL":0.025,"DETAIL_VOXEL":0.0125,"CORE_FACTOR":0.62,"MIN_REGION_FRACTION":0.004,"ROOT_SAFETY_MARGIN_M":0.015,
            "RECURSIVE_MIN_LENGTH_M":0.12,"RECURSIVE_MAX_DEPTH":5,"ENABLE_SECTION_ROOT_SEARCH":True,"THICKNESS":0.02,"D_SHORT":0.005,
            "TOP_BAND_WIDTH":0.01,"AREA_METHOD":"component_radial_fit","ANGULAR_BINS":180,"EXPAND_SPARSE_INTERIOR":True,"MIN_SLICE_POINTS":12,
            "COMPONENT_GAP_M":0.0,"COMPONENT_GAP_FACTOR":4.0,"FIT_NEIGHBOR_BINS":1,"FIT_MIN_POINTS":8,"FIT_MAX_REL_RESIDUAL":0.03,
            "ALLOW_COMPONENT_BAND_EXPANSION":False,"GUARD_OPEN_COMPONENTS":True,"MAX_UNRESOLVED_POINT_FRACTION":0.02,
            "ROOT_AREA_GROWTH_LIMIT":2.5,"ROOT_MAX_CORE_GROWTH":0.1,"CUT_OFFSET_VOXELS":0.0}
    for k,v in params.items(): setattr(P,k,v)
    P.ENABLE_SURFACE_CLOSURE_GATE=False; P.OPEN_VIEWER=False; P.SAVE_ALL_SLICES=False
    P.RADIUS_VALUE=15.0; P.END_LAYERS=2; P.MIN_POINTS_ALPHA=500
    P.validate_parameters(); P.validate_segmentation_parameters()
    rows=list(csv.DictReader(open(os.path.join(SRC,"input_manifest.csv"),encoding="utf-8-sig",errors="replace")))
    out=[]; branch_rows=[]; node_rows=[]; edge_rows=[]
    mapping=[]
    for i,r in enumerate(rows):
        case=r["model"]; cg=os.path.join(ROSA,"case%02d.skeleton.cg"%i)
        V,E=read_cg(cg); paths,G=branch_paths(V,E)
        pts,rgb=read_xyzrgb(r["input_path"])
        # sample paths to a KD tree; assign every original point
        samples=[]; sample_branch=[]
        for bi,path in enumerate(paths):
            for a,b in zip(path[:-1],path[1:]):
                p0=V[a]; p1=V[b]; L=np.linalg.norm(p1-p0); n=max(2,int(L/0.01)+1)
                for t in np.linspace(0,1,n): samples.append(p0+(p1-p0)*t); sample_branch.append(bi)
        tree=cKDTree(np.asarray(samples)); dist,idx=tree.query(pts,k=1)
        labels=np.asarray(sample_branch,dtype=np.int64)[idx]
        # merge branches with <6 points to nearest remaining branch centroid
        changed=True
        while changed:
            changed=False
            counts={int(l):int((labels==l).sum()) for l in np.unique(labels)}
            small=[l for l,c in counts.items() if c<6]
            if small and len(counts)>1:
                l=small[0]; members=labels==l
                others=[x for x in counts if x!=l]
                centers=np.array([samples[np.where(np.asarray(sample_branch)==o)[0][0]] for o in others])
                # nearest other sample to each small point; assign by nearest sample's branch
                for p in pts[members]:
                    d,j=tree.query(p,k=1)
                    b=sample_branch[j]
                    if b==l:
                        # second-nearest via local brute among samples of other branches
                        mask=np.isin(np.asarray(sample_branch),others)
                        dd=np.linalg.norm(np.asarray(samples)[mask]-p,axis=1); b=np.asarray(sample_branch)[mask][np.argmin(dd)]
                    labels[members][0]=b
                # simpler: assign all small members to nearest other sample
                sub=np.asarray(samples)[np.isin(np.asarray(sample_branch),others)]
                subb=np.asarray(sample_branch)[np.isin(np.asarray(sample_branch),others)]
                t2=cKDTree(sub); _,j2=t2.query(pts[members]); labels[members]=subb[j2]
                changed=True
        uniq=[int(x) for x in np.unique(labels)]
        # reindex compact
        remap={old:new for new,old in enumerate(uniq)}; labels=np.array([remap[int(x)] for x in labels],dtype=np.int64)
        base=os.path.join(EXP,"segmentations","rosa",case); os.makedirs(base,exist_ok=True)
        np.save(os.path.join(base,"labels.npy"),labels); np.save(os.path.join(base,"original_indices.npy"),np.arange(len(pts),dtype=np.int64))
        # colors and PCDs
        pal=np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127]],dtype=np.uint8)
        cols=np.zeros((len(pts),3),dtype=float)
        for j,l in enumerate(uniq): cols[labels==j]=pal[j%len(pal)]/255.0
        def write_pcd(points,colors,final):
            tmp=os.path.join(TMP,hashlib.sha1(final.encode()).hexdigest()[:12]+".pcd")
            pc=o3d.geometry.PointCloud(); pc.points=o3d.utility.Vector3dVector(points); pc.colors=o3d.utility.Vector3dVector(colors)
            ok=o3d.io.write_point_cloud(tmp,pc,write_ascii=False,compressed=False)
            if not ok: raise RuntimeError("write pcd")
            os.makedirs(os.path.dirname(final),exist_ok=True); shutil.copy2(tmp,final)
        write_pcd(pts,cols,os.path.join(base,"segmentation_overview.pcd"))
        pd=os.path.join(base,"parts"); os.makedirs(pd,exist_ok=True)
        parts={}
        for j,l in enumerate(uniq):
            ids=np.flatnonzero(labels==j); parts[j]=ids
            write_pcd(pts[ids],np.tile(cols[ids[0]],(len(ids),1)),os.path.join(pd,"part_%03d.pcd"%j))
        # volume
        vol_s=0; vols=[]; part_meta=[]
        for j,ids in parts.items():
            if len(ids)<6: raise RuntimeError("small ROSA part")
            st=time.perf_counter(); res=P.calculate_part(pts[ids]); vol_s+=time.perf_counter()-st
            vols.append(float(res["volume_m3"])); part_meta.append({"label":j,"point_count":len(ids),"volume_m3":float(res["volume_m3"]),"slice_count":len(res["layers"])})
        total=float(np.sum(np.array(vols,dtype=np.float64))); ref=float(r["reference_volume_m3"]); err=100*(total-ref)/ref
        det={"method":"rosa_skeleton_guided","input_sha256":r["input_sha256"],"reference_volume_m3":ref,"computed_volume_m3":total,
             "error_pct":err,"parts":part_meta,"segmentation_seconds":"未记录","volume_seconds":vol_s,"core_seconds":"未记录",
             "coverage":1.0,"source":"ROSA 48d8283... + shared downstream nearest-branch labeling"}
        rp=os.path.join(base,"result.json"); json.dump(det,open(rp,"w",encoding="utf-8"),ensure_ascii=False,indent=2)
        out.append({"record_id":"R%04d"%(len(out)+1),"model":case,"family":r["family"],"variant":r["variant"],
                    "state":"closed" if r["variant"]=="闭合" else "open","method":"rosa_skeleton_guided","method_label":"ROSA skeleton-guided",
                    "input_path":r["input_path"],"input_sha256":r["input_sha256"],"reference_volume_m3":repr(ref),"computed_volume_m3":repr(total),
                    "signed_relative_error_pct":repr(err),"absolute_relative_error_pct":repr(abs(err)),"parts":len(parts),
                    "coverage":"1.0","unassigned_points":0,"segmentation_seconds":"未记录","volume_seconds":repr(vol_s),"core_seconds":"未记录",
                    "status":"ok","diagnostic_status":"rosa_complete","raw_result_path":rp,"raw_result_sha256":sha(rp),"notes":"ROSA skeleton nodes/edges; nearest-branch label assignment; no OBJ/reference used"})
        for bi,path in enumerate(paths):
            branch_rows.append({"case":case,"branch":bi,"node_count":len(path),"length_m":float(sum(np.linalg.norm(V[b]-V[a]) for a,b in zip(path[:-1],path[1:]))),"assigned_points":int((labels==bi).sum())})
        for ni,v in enumerate(V): node_rows.append({"case":case,"node":ni,"x":v[0],"y":v[1],"z":v[2],"degree":G.degree(ni)})
        for a,b in E: edge_rows.append({"case":case,"u":a+1,"v":b+1})
        mapping.append({"case_index":i,"case":case,"cg":cg,"nodes":len(V),"edges":len(E),"branches":len(paths)})
        print(case,"nodes",len(V),"edges",len(E),"branches",len(paths),"parts",len(parts),"vol",total,flush=True)
    for name,rows2 in [("rosa_run_results.csv",out),("rosa_branches.csv",branch_rows),("rosa_nodes.csv",node_rows),("rosa_edges.csv",edge_rows),("rosa_case_mapping.csv",mapping)]:
        p=os.path.join(EXP,name); fields=list(rows2[0])
        with open(p,"w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows2)
    print("DONE",len(out))


if __name__=="__main__": main()
