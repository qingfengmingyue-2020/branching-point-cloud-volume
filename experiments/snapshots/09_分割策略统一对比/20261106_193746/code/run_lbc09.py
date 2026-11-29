# -*- coding: utf-8 -*-
"""LBC-guided segmentation baseline on eight branch point clouds (Windows venv)."""
import os, sys, csv, json, time, hashlib, shutil, importlib.util, contextlib
import numpy as np
import open3d as o3d
import networkx as nx
from scipy.spatial import cKDTree
from pc_skeletor import LBC

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
OLD = r"E:\论文实验\09_分割策略统一对比\20261106_175603"
P05 = r"E:\论文实验\05_规则多分支完整流程\20261106_151914\code\program_v5_closure.py"
TMP = r"D:\lbc_env\pcd_tmp"
os.makedirs(TMP, exist_ok=True)
for d in ["segmentations", "segmentation_labels", "logs", "cases", "code"]:
    os.makedirs(os.path.join(EXP, d), exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def read_pcd(path):
    pcd = o3d.io.read_point_cloud(path)
    return np.asarray(pcd.points).astype(np.float64)


def write_pcd(points, colors, final):
    tmp = os.path.join(TMP, hashlib.sha1(final.encode("utf-8")).hexdigest()[:12] + ".pcd")
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(points); pc.colors = o3d.utility.Vector3dVector(colors)
    ok = o3d.io.write_point_cloud(tmp, pc, write_ascii=False, compressed=False)
    if not ok: raise RuntimeError("write pcd failed")
    os.makedirs(os.path.dirname(final), exist_ok=True); shutil.copy2(tmp, final)


def write_ply(geo, final, kind):
    tmp = os.path.join(TMP, hashlib.sha1(final.encode("utf-8")).hexdigest()[:12] + ".ply")
    if kind == "line":
        ok = o3d.io.write_line_set(tmp, geo, write_ascii=False)
    else:
        ok = o3d.io.write_point_cloud(tmp, geo, write_ascii=False, compressed=False)
    if not ok: raise RuntimeError("write ply failed: " + final)
    os.makedirs(os.path.dirname(final), exist_ok=True); shutil.copy2(tmp, final)


def branch_paths(G):
    terminals = [n for n in G.nodes if G.degree(n) != 2]
    used = set(); paths = []
    for start in sorted(terminals):
        for nbr in G.neighbors(start):
            e = tuple(sorted((start, nbr)))
            if e in used: continue
            path = [start, nbr]; used.add(e); prev, cur = start, nbr
            while cur not in terminals:
                nxt = [x for x in G.neighbors(cur) if x != prev]
                if not nxt: break
                nxt = nxt[0]; e2 = tuple(sorted((cur, nxt)))
                if e2 in used: break
                used.add(e2); path.append(nxt); prev, cur = cur, nxt
            paths.append(path)
    for e in G.edges:
        if tuple(sorted(e)) not in used:
            paths.append([e[0], e[1]]); used.add(tuple(sorted(e)))
    return paths


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("p_lbc", P05); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    params = {"WORKING_VOXEL":0.025,"DETAIL_VOXEL":0.0125,"CORE_FACTOR":0.62,"MIN_REGION_FRACTION":0.004,
              "ROOT_SAFETY_MARGIN_M":0.015,"RECURSIVE_MIN_LENGTH_M":0.12,"RECURSIVE_MAX_DEPTH":5,
              "ENABLE_SECTION_ROOT_SEARCH":True,"THICKNESS":0.02,"D_SHORT":0.005,"TOP_BAND_WIDTH":0.01,
              "AREA_METHOD":"component_radial_fit","ANGULAR_BINS":180,"EXPAND_SPARSE_INTERIOR":True,
              "MIN_SLICE_POINTS":12,"COMPONENT_GAP_M":0.0,"COMPONENT_GAP_FACTOR":4.0,"FIT_NEIGHBOR_BINS":1,
              "FIT_MIN_POINTS":8,"FIT_MAX_REL_RESIDUAL":0.03,"ALLOW_COMPONENT_BAND_EXPANSION":False,
              "GUARD_OPEN_COMPONENTS":True,"MAX_UNRESOLVED_POINT_FRACTION":0.02,"ROOT_AREA_GROWTH_LIMIT":2.5,
              "ROOT_MAX_CORE_GROWTH":0.1,"CUT_OFFSET_VOXELS":0.0}
    for k, v in params.items(): setattr(P, k, v)
    P.ENABLE_SURFACE_CLOSURE_GATE = False; P.OPEN_VIEWER = False; P.SAVE_ALL_SLICES = False
    P.RADIUS_VALUE = 15.0; P.END_LAYERS = 2; P.MIN_POINTS_ALPHA = 500
    P.validate_parameters(); P.validate_segmentation_parameters()
    rows = list(csv.DictReader(open(os.path.join(OLD, "input_manifest.csv"), encoding="utf-8-sig", errors="replace")))
    results = []; branch_rows = []; node_rows = []; edge_rows = []; layer_rows = []
    for i, r in enumerate(rows):
        case = r["model"]; print("LBC", case, flush=True)
        pcd = o3d.io.read_point_cloud(r["input_path"])
        full = np.asarray(pcd.points).astype(np.float64)
        if len(full) != int(r.get("point_count", len(full))): raise RuntimeError("point count")
        down = pcd.voxel_down_sample(0.05)
        st = time.perf_counter()
        with open(os.path.join(EXP, "logs", "lbc__" + case + ".log"), "w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            lbc = LBC(point_cloud=down, down_sample=-1, debug=False, verbose=False)
            lbc.extract_skeleton()
            lbc.extract_topology()
        seg_s = time.perf_counter() - st
        G = lbc.topology_graph
        # positions from graph nodes
        pos = {n: np.asarray(G.nodes[n]["pos"], dtype=float) for n in G.nodes}
        paths = branch_paths(G)
        # sample branch segments for nearest assignment
        samples = []; sample_branch = []
        for bi, path in enumerate(paths):
            for a, b in zip(path[:-1], path[1:]):
                p0, p1 = pos[a], pos[b]; L = np.linalg.norm(p1 - p0); n = max(2, int(L / 0.01) + 1)
                for t in np.linspace(0, 1, n): samples.append(p0 + (p1 - p0) * t); sample_branch.append(bi)
        if not samples: raise RuntimeError("empty skeleton graph")
        tree = cKDTree(np.asarray(samples)); dist, idx = tree.query(full, k=1)
        labels = np.asarray(sample_branch, dtype=np.int64)[idx]
        # merge branches with <6 assigned points to nearest other branch
        changed = True
        while changed:
            changed = False
            counts = {int(l): int((labels == l).sum()) for l in np.unique(labels)}
            small = [l for l, c in counts.items() if c < 6]
            if small and len(counts) > 1:
                l = small[0]; members = labels == l
                others = [x for x in counts if x != l]
                mask = np.isin(np.asarray(sample_branch), others)
                sub = np.asarray(samples)[mask]; subb = np.asarray(sample_branch)[mask]
                _, j = cKDTree(sub).query(full[members]); labels[members] = subb[j]
                changed = True
        uniq = [int(x) for x in np.unique(labels)]
        remap = {old: new for new, old in enumerate(uniq)}; labels = np.array([remap[int(x)] for x in labels], dtype=np.int64)
        # outputs
        base = os.path.join(EXP, "segmentations", "lbc", case); os.makedirs(base, exist_ok=True)
        write_ply(lbc.contracted_point_cloud, os.path.join(base, "contracted.ply"), "point")
        write_ply(lbc.skeleton, os.path.join(base, "skeleton.ply"), "point")
        write_ply(lbc.topology, os.path.join(base, "topology.ply"), "line")
        nx.write_gpickle(G, os.path.join(base, "topology_graph.gpickle"))
        np.save(os.path.join(base, "labels.npy"), labels); np.save(os.path.join(base, "original_indices.npy"), np.arange(len(full), dtype=np.int64))
        pal = np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127]], dtype=np.uint8)
        cols = np.zeros((len(full), 3), dtype=float)
        for j, l in enumerate(uniq): cols[labels == j] = pal[j % len(pal)] / 255.0
        write_pcd(full, cols, os.path.join(base, "segmentation_overview.pcd"))
        pd = os.path.join(base, "parts"); os.makedirs(pd, exist_ok=True)
        parts = {}
        for j, l in enumerate(uniq):
            ids = np.flatnonzero(labels == j); parts[j] = ids
            write_pcd(full[ids], np.tile(cols[ids[0]], (len(ids), 1)), os.path.join(pd, "part_%03d.pcd" % j))
        # volume
        vol_s = 0.0; vol_parts = []; part_layers = {}; total = 0.0
        for j, ids in parts.items():
            if len(ids) < 6: raise RuntimeError("small part")
            st = time.perf_counter(); res = P.calculate_part(full[ids]); vol_s += time.perf_counter() - st
            vol_parts.append(float(res["volume_m3"])); total += float(res["volume_m3"])
            part_layers[str(j)] = res["layers"]
            for layer in res["layers"]:
                layer_rows.append({"case":case,"method":"lbc","part":j,"layer":layer.get("layer"),"s_m":layer.get("s_m"),
                                   "raw_points":layer.get("raw_point_count"),"area_m2":layer.get("area_m2"),
                                   "area_route":layer.get("area_route",""),"interval_m":layer.get("interval_to_next_m"),
                                   "interval_volume_m3":layer.get("interval_volume_m3"),"flags":json.dumps(layer.get("flags",[]))})
        ref = float(r["reference_volume_m3"]); err = 100 * (total - ref) / ref
        det = {"method":"lbc_skeleton_guided","model":case,"input_sha256":r["input_sha256"],"reference_volume_m3":ref,
               "computed_volume_m3":total,"signed_relative_error_pct":err,"parts":len(parts),"coverage":1.0,
               "segmentation_seconds":seg_s,"volume_seconds":vol_s,"core_seconds":seg_s+vol_s,
               "skeleton_nodes":G.number_of_nodes(),"skeleton_edges":G.number_of_edges(),"branches":len(paths),
               "downsample_voxel_m":0.05,"lbc_input_points":len(down.points),"lbc_filtered_points":len(lbc.pcd.points),
               "upstream":"pc-skeletor LBC bf93f924...; default contraction parameters",
               "downstream":"branch paths + nearest branch assignment (ours)"}
        rp = os.path.join(base, "result.json"); json.dump(det, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump(part_layers, open(os.path.join(base, "layers.json"), "w", encoding="utf-8"), ensure_ascii=False)
        with open(os.path.join(base, "part_map.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["label","part","point_count"])
            for j, ids in parts.items(): w.writerow([j,"part_%03d" % j,len(ids)])
        rows.append({"record_id":"R%04d"%(len(results)+1),"model":case,"family":r["family"],"variant":r["variant"],
                     "state":"closed" if r["variant"]=="闭合" else "open","method":"lbc_skeleton_guided",
                     "method_label":"LBC skeleton-guided","input_path":r["input_path"],"input_sha256":r["input_sha256"],
                     "reference_volume_m3":repr(ref),"computed_volume_m3":repr(total),"signed_relative_error_pct":repr(err),
                     "absolute_relative_error_pct":repr(abs(err)),"parts":len(parts),"coverage":"1.0","unassigned_points":0,
                     "status":"ok","diagnostic_status":"lbc_complete","segmentation_seconds":repr(seg_s),
                     "volume_seconds":repr(vol_s),"core_seconds":repr(seg_s+vol_s),"record_origin":"new_lbc_20261106_193746",
                     "raw_result_path":rp,"raw_result_sha256":sha(rp),"notes":"LBC contraction/topology; downstream point assignment"})
        for bi, path in enumerate(paths):
            branch_rows.append({"case":case,"branch":bi,"node_count":len(path),"length_m":float(sum(np.linalg.norm(pos[b]-pos[a]) for a,b in zip(path[:-1],path[1:]))),"assigned_points":int((labels==bi).sum())})
        for n in G.nodes: node_rows.append({"case":case,"node":int(n),"x":pos[n][0],"y":pos[n][1],"z":pos[n][2],"degree":G.degree(n)})
        for a,b in G.edges: edge_rows.append({"case":case,"u":int(a),"v":int(b)})
        results.append(rows[-1])
        print(case, "nodes", G.number_of_nodes(), "edges", G.number_of_edges(), "branches", len(paths), "parts", len(parts), "vol", total, flush=True)
    for name, data in [("lbc_run_results.csv", results), ("lbc_branches.csv", branch_rows), ("lbc_nodes.csv", node_rows), ("lbc_edges.csv", edge_rows), ("lbc_layers.csv", layer_rows)]:
        with open(os.path.join(EXP, name), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print("DONE", len(results))


if __name__ == "__main__": main()
