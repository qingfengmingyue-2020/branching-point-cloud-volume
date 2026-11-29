# -*- coding: utf-8 -*-
"""Post-process segmentation artifacts: save labels/PCDs with ASCII-safe temp paths."""
import os, csv, shutil, hashlib, json
import numpy as np
import open3d as o3d

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_175603"
WORK = r"D:\seg09_work\20261106_175603"
TMP = os.path.join(WORK, "pcd_tmp")
os.makedirs(TMP, exist_ok=True)
PALETTE = np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127],[188,189,34],[227,119,194]], dtype=np.uint8)


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def read_xyzrgb(path):
    with open(path,"rb") as f:
        hdr={}
        while True:
            line=f.readline(); s=line.decode("ascii","replace").strip()
            if not s or s.startswith("#"): continue
            p=s.split(); hdr[p[0].upper()]=p[1:]
            if p[0].upper()=="DATA": off=f.tell(); break
    fields=hdr["FIELDS"]; sizes=[int(x) for x in hdr["SIZE"]]; types=hdr["TYPE"]; counts=[int(x) for x in hdr.get("COUNT",["1"]*len(fields))]
    n=int(hdr["POINTS"][0]); kind={"F":"f","U":"u","I":"i"}
    dt=np.dtype([(x,"<"+kind[t]+str(sz),(c,)) for x,sz,t,c in zip(fields,sizes,types,counts)])
    with open(path,"rb") as f:
        f.seek(off); a=np.fromfile(f,dt,count=n)
    xyz=np.column_stack([a["x"][:,0],a["y"][:,0],a["z"][:,0]]).astype(np.float64)
    rgb=a["rgb"][:,0].view(np.uint32) if "rgb" in fields else np.zeros(n,dtype=np.uint32)
    return xyz,rgb


def write_pcd(points, colors, final_path):
    """Write to ASCII temp then copy to the Chinese final path."""
    tmp = os.path.join(TMP, hashlib.sha1(final_path.encode("utf-8")).hexdigest()[:16] + ".pcd")
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    pc.colors = o3d.utility.Vector3dVector(colors)
    ok = o3d.io.write_point_cloud(tmp, pc, write_ascii=False, compressed=False)
    if not ok or not os.path.exists(tmp):
        raise RuntimeError("temp PCD write failed: " + tmp)
    os.makedirs(os.path.dirname(final_path), exist_ok=True)
    shutil.copy2(tmp, final_path)


def main():
    manifest = list(csv.DictReader(open(os.path.join(EXP, "input_manifest.csv"), encoding="utf-8-sig")))
    rows = list(csv.DictReader(open(os.path.join(EXP, "run_results.csv"), encoding="utf-8-sig")))
    for r in rows:
        if r["status"] == "unavailable": continue
        model = r["model"]; method = r["method"]
        meta = next(m for m in manifest if m["model"] == model)
        points, rgb = read_xyzrgb(meta["input_path"])
        base = os.path.join(EXP, "segmentations", method, model)
        label_file = os.path.join(base, "labels.npy")
        if not os.path.exists(label_file):
            # region labels: recover from C++ ASCII work
            safe = hashlib.sha1((method + "__" + model).encode("utf-8")).hexdigest()[:12]
            src = os.path.join(WORK, "cxx_labels", safe + ".bin")
            if not os.path.exists(src):
                print("SKIP missing labels", method, model); continue
            labels = np.fromfile(src, dtype=np.int32).astype(np.int64)
            os.makedirs(base, exist_ok=True)
            np.save(label_file, labels)
            np.save(os.path.join(base, "original_indices.npy"), np.arange(len(points), dtype=np.int64))
        else:
            labels = np.load(label_file)
        if len(labels) != len(points): raise RuntimeError("label mismatch %s %s" % (method, model))
        # labels and indices in dedicated directory
        ld = os.path.join(EXP, "segmentation_labels", method); os.makedirs(ld, exist_ok=True)
        np.save(os.path.join(ld, model + "_labels.npy"), labels)
        np.save(os.path.join(ld, model + "_indices.npy"), np.arange(len(points), dtype=np.int64))
        cols = np.zeros((len(points), 3), dtype=np.float64)
        for i, lab in enumerate([x for x in np.unique(labels) if x >= 0]):
            cols[labels == lab] = PALETTE[i % len(PALETTE)] / 255.0
        write_pcd(points, cols, os.path.join(base, "segmentation_overview.pcd"))
        parts = {}
        for lab in [int(x) for x in np.unique(labels) if x >= 0]:
            idx = np.flatnonzero(labels == lab)
            if len(idx) >= 6: parts[lab] = idx
        if parts:
            pd = os.path.join(base, "parts"); os.makedirs(pd, exist_ok=True)
            for lab, idx in parts.items():
                cc = np.tile(cols[idx[0]], (len(idx), 1))
                write_pcd(points[idx], cc, os.path.join(pd, "part_%03d.pcd" % lab))
        # part map
        with open(os.path.join(base, "part_map.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["label", "part", "point_count"])
            for n, (lab, idx) in enumerate(sorted(parts.items()), 1):
                w.writerow([lab, "part_%03d" % lab, len(idx)])
        print(method, model, "parts", len(parts), "labels", len(np.unique(labels)), flush=True)


if __name__ == "__main__":
    main()
