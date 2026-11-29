# -*- coding: utf-8 -*-
"""Replay LBC segmentation to measure LBC+mapping time; labels are compared, not replaced."""
import os, csv, json, time, pickle
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from pc_skeletor import LBC

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
OLD = r"E:\论文实验\09_分割策略统一对比\20261106_175603"


def branch_paths(G):
    terms = [n for n in G.nodes if G.degree(n) != 2]; used = set(); paths = []
    for s in sorted(terms):
        for nb in G.neighbors(s):
            e = tuple(sorted((s, nb)))
            if e in used: continue
            p = [s, nb]; used.add(e); prev, cur = s, nb
            while cur not in terms:
                nx_ = [x for x in G.neighbors(cur) if x != prev]
                if not nx_: break
                nx_ = nx_[0]; e2 = tuple(sorted((cur, nx_)))
                if e2 in used: break
                used.add(e2); p.append(nx_); prev, cur = cur, nx_
            paths.append(p)
    return paths


def main():
    rows = list(csv.DictReader(open(os.path.join(OLD, "input_manifest.csv"), encoding="utf-8-sig", errors="replace")))
    out = []
    for r in rows:
        case = r["model"]; print(case, flush=True)
        pcd = o3d.io.read_point_cloud(r["input_path"]); full = np.asarray(pcd.points).astype(float)
        down = pcd.voxel_down_sample(0.05)
        st = time.perf_counter()
        lbc = LBC(point_cloud=down, down_sample=-1, debug=False, verbose=False)
        lbc.extract_skeleton(); lbc.extract_topology()
        t_lbc = time.perf_counter() - st
        G = lbc.topology_graph; pos = {n: np.asarray(G.nodes[n]["pos"], dtype=float) for n in G.nodes}
        paths = branch_paths(G); samples = []; sb = []
        for bi, p in enumerate(paths):
            for a, b in zip(p[:-1], p[1:]):
                p0, p1 = pos[a], pos[b]; L = np.linalg.norm(p1 - p0); n = max(2, int(L / 0.01) + 1)
                for t in np.linspace(0, 1, n): samples.append(p0 + (p1 - p0) * t); sb.append(bi)
        st = time.perf_counter(); tree = cKDTree(np.asarray(samples)); _, idx = tree.query(full, k=1)
        labels = np.asarray(sb, dtype=np.int64)[idx]; t_map = time.perf_counter() - st
        # merge as in formal run (timing includes it)
        st2 = time.perf_counter(); changed = True
        while changed:
            changed = False; counts = {int(l): int((labels == l).sum()) for l in np.unique(labels)}
            small = [l for l, c in counts.items() if c < 6]
            if small and len(counts) > 1:
                l = small[0]; mem = labels == l; others = [x for x in counts if x != l]
                mask = np.isin(np.asarray(sb), others); sub = np.asarray(samples)[mask]; subb = np.asarray(sb)[mask]
                _, j = cKDTree(sub).query(full[mem]); labels[mem] = subb[j]; changed = True
        t_map += time.perf_counter() - st2
        saved = np.load(os.path.join(EXP, "segmentations", "lbc", case, "labels.npy"))
        # compare partition, not necessarily IDs
        same = len(saved) == len(labels) and len(np.unique(np.column_stack([saved, labels]), axis=0)) == len(np.unique(saved))
        out.append({"model": case, "lbc_seconds": repr(t_lbc), "mapping_seconds": repr(t_map),
                    "segmentation_total_seconds": repr(t_lbc + t_map), "labels_equal_partition": bool(same)})
    with open(os.path.join(EXP, "lbc_timing.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    # update result json / run rows
    timing = {x["model"]: x for x in out}
    rr = list(csv.DictReader(open(os.path.join(EXP, "lbc_run_results.csv"), encoding="utf-8-sig")))
    for r in rr:
        t = timing[r["model"]]
        r["segmentation_seconds"] = t["segmentation_total_seconds"]
        r["core_seconds"] = repr(float(r["segmentation_seconds"]) + float(r["volume_seconds"]))
        p = os.path.join(EXP, "segmentations", "lbc", r["model"], "result.json")
        d = json.load(open(p, encoding="utf-8")); d["segmentation_seconds"] = float(r["segmentation_seconds"]); d["segmentation_lbc_seconds"] = float(t["lbc_seconds"]); d["mapping_seconds"] = float(t["mapping_seconds"]); d["core_seconds"] = float(r["core_seconds"]); d["timing_note"] = "LBC + topology + branch mapping + label merge; input read excluded"
        json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(os.path.join(EXP, "lbc_run_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    print("timing done", out)


if __name__ == "__main__": main()
