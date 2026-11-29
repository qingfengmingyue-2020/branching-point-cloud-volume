# -*- coding: utf-8 -*-
"""Run LBC on six animal shapes and export full labels/layers/volume."""
import os, csv, json, time, hashlib, shutil, contextlib
import numpy as np
import open3d as o3d
import networkx as nx
from pc_skeletor import LBC
from animal_common import export, labels_from_graph

EXP = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
TMP = r"D:\animal10_work\pcd_tmp"
os.makedirs(TMP, exist_ok=True)
PLY_TMP = r"D:\animal10_work\ply_tmp"
os.makedirs(PLY_TMP, exist_ok=True)


def write_ply(obj, final, kind):
    tmp = os.path.join(PLY_TMP, hashlib.sha1(final.encode()).hexdigest()[:12] + ".ply")
    if kind == "line": ok = o3d.io.write_line_set(tmp, obj, write_ascii=False)
    else: ok = o3d.io.write_point_cloud(tmp, obj, write_ascii=False, compressed=False)
    if not ok: raise RuntimeError("ply write " + final)
    os.makedirs(os.path.dirname(final), exist_ok=True); shutil.copy2(tmp, final)


def main():
    rows = list(csv.DictReader(open(os.path.join(EXP, "input_manifest.csv"), encoding="utf-8-sig")))
    out = []
    for r in rows:
        print("LBC", r["english"], flush=True)
        pcd = o3d.io.read_point_cloud(r["input_path"]); full = np.asarray(pcd.points).astype(float)
        st = time.perf_counter()
        down = pcd.voxel_down_sample(0.05)
        with open(os.path.join(EXP, "logs", "lbc__" + r["english"] + ".log"), "w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            lbc = LBC(point_cloud=down, down_sample=-1, debug=False, verbose=False)
            lbc.extract_skeleton(); lbc.extract_topology()
        G = lbc.topology_graph
        labels, paths, pos = labels_from_graph(full, G, sample_step=0.01)
        seg_s = time.perf_counter() - st
        base = os.path.join(EXP, "segmentations", "lbc", r["english"]); os.makedirs(base, exist_ok=True)
        write_ply(lbc.contracted_point_cloud, os.path.join(base, "contracted.ply"), "point")
        write_ply(lbc.skeleton, os.path.join(base, "skeleton.ply"), "point")
        write_ply(lbc.topology, os.path.join(base, "topology.ply"), "line")
        nx.write_gpickle(G, os.path.join(base, "topology_graph.gpickle"))
        det, rp = export("lbc", r, full, labels, seg_s, G, extra={"lbc_input_points": len(down.points), "lbc_filtered_points": len(lbc.pcd.points), "downsample_voxel_m": 0.05, "contraction_default": True})
        # save node/edge tables alongside
        with open(os.path.join(base, "nodes.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["node", "x", "y", "z", "degree"])
            for n in G.nodes:
                p = pos[n]; w.writerow([int(n), p[0], p[1], p[2], G.degree(n)])
        with open(os.path.join(base, "edges.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["u", "v"])
            for a, b in G.edges: w.writerow([int(a), int(b)])
        out.append({"model": r["model"], "english": r["english"], "volume": det["computed_volume_m3"], "err": det["signed_relative_error_pct"],
                    "parts": det["parts"], "seg": seg_s, "vol_s": det["volume_seconds"], "core": det["core_seconds"], "result_path": rp,
                    "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "branches": len(paths)})
        print(r["english"], "parts", det["parts"], "err", det["signed_relative_error_pct"], "sec", seg_s, flush=True)
    with open(os.path.join(EXP, "lbc_animal_run_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__": main()
