# -*- coding: utf-8 -*-
"""Round 09: six segmentation strategies with the frozen volume function."""
import os, sys, csv, json, time, shutil, hashlib, importlib.util, traceback, subprocess, platform
from contextlib import redirect_stdout, redirect_stderr
import numpy as np
import open3d as o3d

ROOT = r"G:\deepseek做多分支点云体积计算"
P05 = r"E:\论文实验\05_规则多分支完整流程\20261106_151914"
CLOSED = r"E:\论文实验\分支闭合点云"
OPEN = r"E:\论文实验\分支开口点云"
TOOL = os.path.join(ROOT, "segmentation_tools", "x64", "Release", "segment_tool.exe")
TOOL_SRC = os.path.join(ROOT, "segmentation_tools", "segment_tool.cpp")
WORK = r"D:\seg09_work\20261106_175603"
TS = "20261106_175603"
EXP = os.path.join(r"E:\论文实验\09_分割策略统一对比", TS)
CODE = os.path.join(EXP, "code"); CASES = os.path.join(EXP, "cases"); LOGS = os.path.join(EXP, "logs")
LAB = os.path.join(EXP, "segmentation_labels"); SEG = os.path.join(EXP, "segmentations")
REPORT = os.path.join(EXP, "report"); FIG = os.path.join(EXP, "figures")
for d in (EXP, CODE, CASES, LOGS, LAB, SEG, REPORT, FIG, WORK):
    os.makedirs(d, exist_ok=True)
for d in ("closed", "open", "cxx_labels"):
    os.makedirs(os.path.join(WORK, d), exist_ok=True)

P = None
PARAMS = None
program_sha = None; tool_sha = None; tool_src_sha = None
rows = []; failures = []; attempts = []; summary_rows = []


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def full(v):
    return "" if v is None else repr(float(v))


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_csv(name, rows_, fields=None):
    path = name if os.path.isabs(name) else os.path.join(EXP, name)
    if not rows_: return
    fields = fields or list(rows_[0])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows_)


def save_results():
    if rows:
        write_csv("run_results.csv", rows)


def read_xyzrgb(path):
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline()
            if not line: raise ValueError("bad pcd")
            s = line.decode("ascii", "replace").strip()
            if not s or s.startswith("#"): continue
            p = s.split(); hdr[p[0].upper()] = p[1:]
            if p[0].upper() == "DATA": off = f.tell(); break
    fields = hdr["FIELDS"]; sizes = [int(x) for x in hdr["SIZE"]]; types = hdr["TYPE"]
    counts = [int(x) for x in hdr.get("COUNT", ["1"] * len(fields))]
    n = int(hdr["POINTS"][0]); kind = {"F": "f", "U": "u", "I": "i"}
    dt = np.dtype([(x, "<" + kind[t] + str(sz), (c,)) for x, sz, t, c in zip(fields, sizes, types, counts)])
    with open(path, "rb") as f:
        f.seek(off); a = np.fromfile(f, dtype=dt, count=n)
    xyz = np.column_stack([a["x"][:, 0], a["y"][:, 0], a["z"][:, 0]]).astype(np.float64)
    rgb = a["rgb"][:, 0].view(np.uint32) if "rgb" in fields else np.zeros(n, dtype=np.uint32)
    return xyz, rgb, n


def add_row(meta, method, status, vol, seg_s, vol_s, core_s, parts, coverage, unassigned, notes, raw_path, diagnostic, stage=""):
    ref = float(meta["reference_volume_m3"]); e = None if vol is None else 100 * (vol - ref) / ref
    rows.append({"record_id": "R%04d" % (len(rows) + 1), "model": meta["model"], "family": meta["family"],
                 "variant": meta["variant"], "state": "closed" if meta["variant"] == "闭合" else "open",
                 "method": method, "input_path": meta["input_path"], "input_sha256": meta["input_sha256"],
                 "reference_volume_m3": full(ref), "computed_volume_m3": full(vol),
                 "signed_relative_error_pct": full(e), "absolute_relative_error_pct": full(abs(e) if e is not None else None),
                 "segmentation_seconds": full(seg_s), "volume_seconds": full(vol_s), "core_seconds": full(core_s),
                 "status": status, "failure_stage": stage, "parts": parts, "coverage": full(coverage),
                 "unassigned_points": unassigned, "diagnostic_status": diagnostic,
                 "raw_result_path": raw_path, "raw_result_sha256": sha(raw_path) if raw_path and os.path.exists(raw_path) else "",
                 "notes": notes, "program_sha256": program_sha, "segmentation_tool_sha256": tool_sha})
    save_results()


def save_colored(meta, method, labels, points, rgb, parts):
    base = os.path.join(SEG, method, meta["model"]); os.makedirs(base, exist_ok=True)
    palette = np.array([[43, 123, 186], [217, 83, 79], [92, 184, 92], [240, 173, 78], [148, 103, 189],
                        [23, 190, 207], [255, 127, 14], [127, 127, 127], [188, 189, 34], [227, 119, 194]], dtype=np.uint8)
    cols = np.zeros((len(points), 3), dtype=np.uint8)
    for i, lab in enumerate(np.unique(labels)):
        if lab < 0: cols[labels == lab] = (0, 0, 0)
        else: cols[labels == lab] = palette[i % len(palette)]
    ov = o3d.geometry.PointCloud(); ov.points = o3d.utility.Vector3dVector(points); ov.colors = o3d.utility.Vector3dVector(cols / 255.0)
    o3d.io.write_point_cloud(os.path.join(base, "segmentation_overview.pcd"), ov)
    pd = os.path.join(base, "parts"); os.makedirs(pd, exist_ok=True)
    for lab, idx in parts.items():
        p = o3d.geometry.PointCloud(); p.points = o3d.utility.Vector3dVector(points[idx]); p.colors = o3d.utility.Vector3dVector(np.tile(cols[idx[0]] / 255.0, (len(idx), 1)))
        o3d.io.write_point_cloud(os.path.join(pd, "part_%03d.pcd" % lab), p)
    np.save(os.path.join(base, "labels.npy"), labels)
    np.save(os.path.join(base, "original_indices.npy"), np.arange(len(points), dtype=np.int64))


def compute_from_labels(meta, method, labels, points, events=None, seg_seconds=0.0):
    unassigned = int(np.sum(labels < 0)); coverage = float(np.sum(labels >= 0) / len(labels)) if len(labels) else 0
    if unassigned > 0:
        add_row(meta, method, "incomplete", None, seg_seconds, 0, seg_seconds, 0, coverage, unassigned,
                "unassigned points retained as -1; no complete total computed", "", "segmentation_incomplete", "segmentation")
        failures.append({"record_id": rows[-1]["record_id"], "model": meta["model"], "method": method,
                         "status": "incomplete", "failure_stage": "segmentation", "reason": "unassigned points > 0"})
        return
    unique = [int(x) for x in np.unique(labels)]
    if len(unique) < 1: raise RuntimeError("no labels")
    parts = {}; volumes = []; layers_all = {}
    vol_s = 0.0
    parts_meta = []
    for i, lab in enumerate(unique):
        idx = np.flatnonzero(labels == lab)
        if len(idx) < 6:
            add_row(meta, method, "incomplete", None, seg_seconds, vol_s, seg_seconds + vol_s, len(unique), coverage, 0,
                    "component with fewer than 6 points; not deleted or zeroed", "", "segmentation_incomplete", "segmentation")
            failures.append({"record_id": rows[-1]["record_id"], "model": meta["model"], "method": method,
                             "status": "incomplete", "failure_stage": "segmentation", "reason": "small component <6 points"})
            return
        st = time.perf_counter()
        try:
            res = P.calculate_part(points[idx])
        except Exception as err:
            vol_s += time.perf_counter() - st
            add_row(meta, method, "failed", None, seg_seconds, vol_s, seg_seconds + vol_s, len(unique), coverage, 0,
                    "calculate_part failed: " + repr(err)[:500], "", "volume_failed", "volume")
            failures.append({"record_id": rows[-1]["record_id"], "model": meta["model"], "method": method,
                             "status": "failed", "failure_stage": "volume", "reason": repr(err)[:500]})
            return
        vol_s += time.perf_counter() - st
        parts[lab] = idx; volumes.append(float(res["volume_m3"])); layers_all[str(lab)] = res["layers"]
        parts_meta.append({"label": lab, "point_count": int(len(idx)), "volume_m3": float(res["volume_m3"]),
                           "slice_count": len(res["layers"]), "area_route_counts": res.get("area_route_counts", {}),
                           "warnings": res.get("warnings", {})})
    total = float(np.sum(np.array(volumes, dtype=np.float64)))
    base = os.path.join(CASES, method, meta["model"]); os.makedirs(base, exist_ok=True)
    raw = os.path.join(base, "result.json")
    write_json(raw, {"method": method, "model": meta["model"], "input_sha256": meta["input_sha256"],
                     "reference_volume_m3": float(meta["reference_volume_m3"]), "computed_volume_m3": total,
                     "parts": parts_meta, "labels": labels.tolist(), "segmentation_seconds": seg_seconds,
                     "volume_seconds": vol_s, "core_seconds": seg_seconds + vol_s, "coverage": coverage})
    write_json(os.path.join(base, "layers.json"), layers_all)
    save_colored(meta, method, labels, points, None, parts)
    add_row(meta, method, "ok", total, seg_seconds, vol_s, seg_seconds + vol_s, len(parts), coverage, 0,
            "complete partition; total is unrounded sum of parts", raw,
            "voxel_fill_not_applicable" if method == "no_segmentation" else "segmentation_complete", "")
    attempts.append({"attempt_id": "A%04d" % (len(attempts) + 1), "model": meta["model"], "method": method,
                     "status": "ok", "reason": "", "log_path": os.path.relpath(raw, EXP).replace("\\", "/"), "included_in_final": "True"})


def run_proposed(meta, points):
    st = time.perf_counter()
    with open(os.path.join(LOGS, "proposed__" + meta["model"] + ".log"), "w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        labels, events, seg = P.segment_in_memory(points)
    seg_s = time.perf_counter() - st
    compute_from_labels(meta, "proposed_thickness", labels, points, events, seg_s)


def run_no_seg(meta, points):
    labels = np.zeros(len(points), dtype=np.int64)
    compute_from_labels(meta, "no_segmentation", labels, points, None, 0.0)


def run_tool(meta, points, method):
    # stage ASCII input
    safe = hashlib.sha1((method + "__" + meta["model"]).encode("utf-8")).hexdigest()[:12]
    stage = os.path.join(WORK, "inputs", safe + ".pcd")
    os.makedirs(os.path.dirname(stage), exist_ok=True)
    shutil.copy2(meta["input_path"], stage)
    if sha(stage) != meta["input_sha256"]:
        raise RuntimeError("staged input hash mismatch")
    label_path = os.path.join(WORK, "cxx_labels", safe + ".bin")
    summary_path = os.path.join(WORK, "cxx_labels", safe + ".txt")
    env = os.environ.copy(); env["PATH"] = r"D:\PCL\PCL 1.12.1\bin;D:\PCL\PCL 1.12.1\3rdParty\VTK\bin;" + env.get("PATH", "")
    cmd = [TOOL, stage, method, label_path, summary_path, "0.02", "0.10", "0.03", "100"]
    st = time.perf_counter(); proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.perf_counter() - st
    with open(os.path.join(LOGS, method + "__" + safe + ".stdout.txt"), "w", encoding="utf-8") as f:
        f.write(proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0 or not os.path.exists(label_path):
        add_row(meta, method, "failed", None, wall, 0, wall, 0, 0, 0,
                "segment_tool failed: " + (proc.stderr or proc.stdout)[-500:], summary_path, "segmentation_failed", "segmentation")
        failures.append({"record_id": rows[-1]["record_id"], "model": meta["model"], "method": method,
                         "status": "failed", "failure_stage": "segmentation", "reason": (proc.stderr or proc.stdout)[-500:]})
        return
    labels = np.fromfile(label_path, dtype=np.int32).astype(np.int64)
    if len(labels) != len(points): raise RuntimeError("label length mismatch")
    # use tool-reported segmentation time if available
    seg_s = wall
    try:
        for line in open(summary_path, encoding="utf-8"):
            if line.startswith("seconds="): seg_s = float(line.split("=")[1])
    except Exception: pass
    compute_from_labels(meta, method, labels, points, None, seg_s)


def main():
    global P, PARAMS, program_sha, tool_sha, tool_src_sha
    # code snapshot
    for n in ["program_v5_closure.py"]:
        shutil.copy2(os.path.join(P05, "code", n), os.path.join(CODE, n))
    shutil.copy2(TOOL_SRC, os.path.join(CODE, "segment_tool.cpp")); shutil.copy2(__file__, os.path.join(CODE, "run_seg09.py"))
    program_sha = sha(os.path.join(CODE, "program_v5_closure.py")); tool_src_sha = sha(os.path.join(CODE, "segment_tool.cpp")); tool_sha = sha(TOOL)
    spec = importlib.util.spec_from_file_location("p09", os.path.join(CODE, "program_v5_closure.py")); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    P.ENABLE_SURFACE_CLOSURE_GATE = False; P.OPEN_VIEWER = False; P.SAVE_ALL_SLICES = False
    PARAMS = {"WORKING_VOXEL": 0.025, "DETAIL_VOXEL": 0.0125, "CORE_FACTOR": 0.62, "MIN_REGION_FRACTION": 0.004,
              "ROOT_SAFETY_MARGIN_M": 0.015, "RECURSIVE_MIN_LENGTH_M": 0.12, "RECURSIVE_MAX_DEPTH": 5,
              "ENABLE_SECTION_ROOT_SEARCH": True, "THICKNESS": 0.02, "D_SHORT": 0.005, "TOP_BAND_WIDTH": 0.01,
              "AREA_METHOD": "component_radial_fit", "ANGULAR_BINS": 180, "EXPAND_SPARSE_INTERIOR": True,
              "MIN_SLICE_POINTS": 12, "COMPONENT_GAP_M": 0.0, "COMPONENT_GAP_FACTOR": 4.0, "FIT_NEIGHBOR_BINS": 1,
              "FIT_MIN_POINTS": 8, "FIT_MAX_REL_RESIDUAL": 0.03, "ALLOW_COMPONENT_BAND_EXPANSION": False,
              "GUARD_OPEN_COMPONENTS": True, "MAX_UNRESOLVED_POINT_FRACTION": 0.02, "ROOT_AREA_GROWTH_LIMIT": 2.5,
              "ROOT_MAX_CORE_GROWTH": 0.1, "CUT_OFFSET_VOXELS": 0.0}
    for k, v in PARAMS.items(): setattr(P, k, v)
    P.RADIUS_VALUE = 15.0; P.END_LAYERS = 2; P.MIN_POINTS_ALPHA = 500
    P.validate_parameters(); P.validate_segmentation_parameters()
    # input manifest from 05 manifest names
    m05 = json.load(open(os.path.join(P05, "manifest.json"), encoding="utf-8"))
    inputs = []
    for x in m05["inputs"]:
        name = x["name"]; variant = x["variant"]
        directory = CLOSED if variant == "闭合" else OPEN
        path = os.path.join(directory, name + ".pcd")
        xyz, rgb, n = read_xyzrgb(path)
        meta = {"model": name, "family": x["family"], "variant": variant, "input_path": path,
                "input_sha256": sha(path), "reference_volume_m3": float(x["reference_volume_m3"]),
                "point_count": n, "unique_rgb_values": int(len(np.unique(rgb))), "units": "m"}
        if n != int(x["point_count"]): raise RuntimeError("point count " + name)
        if meta["unique_rgb_values"] != 1: raise RuntimeError("not solid " + name)
        if variant != "闭合":
            idx = np.load(os.path.join(OPEN, "来源索引", name + "_索引.npz"))
            kept = idx["kept_source_indices"].astype(np.int64)
            closed_path = os.path.join(CLOSED, x["family"] + "_零壁厚_闭合.pcd")
            cxyz, crgb, cn = read_xyzrgb(closed_path)
            if not np.array_equal(cxyz[kept], xyz) or not np.array_equal(crgb[kept], rgb):
                raise RuntimeError("open not exact subset " + name)
            meta["removed_points"] = int(len(idx["removed_source_indices"]))
        else:
            meta["removed_points"] = 0
        inputs.append(meta)
    write_csv("input_manifest.csv", inputs)
    write_json("parameters.json", {"frozen_parameters": PARAMS, "gate_enabled": False,
                                   "volume_function": "program_v5_closure.calculate_part",
                                   "segmentation_tool": {"path": TOOL, "sha256": tool_sha, "source_sha256": tool_src_sha,
                                                         "lccp": {"voxel": 0.02, "seed": 0.10, "normal_radius": 0.03, "min_size": 100,
                                                                  "concavity_deg": 10, "k_factor": 1, "color_importance": 0},
                                                         "region_growing": {"normal_radius": 0.03, "neighbors": 30, "smoothness_deg": 3,
                                                                            "curvature": 1.0, "min_size": 100}}})
    write_json("environment.json", {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                                    "open3d": o3d.__version__, "pcl": "1.12.1", "vtk": "9.1", "program_sha256": program_sha,
                                    "tool_sha256": tool_sha, "tool_source_sha256": tool_src_sha})
    # run proposed/no-seg/LCCP/region
    for meta in inputs:
        name = meta["model"]; print("proposed", name, flush=True)
        points = P.read_points(meta["input_path"])
        run_proposed(meta, points)
        print("no_seg", name, flush=True)
        run_no_seg(meta, points)
        print("lccp", name, flush=True)
        run_tool(meta, points, "lccp")
        print("region", name, flush=True)
        run_tool(meta, points, "region")
    # unavailable rows L1/ROSA
    for meta in inputs:
        for method in ["l1_medial", "rosa"]:
            add_row(meta, method, "unavailable", None, None, None, None, 0, 0, meta["point_count"],
                    "no reliable implementation available; not substituted", "", "method_unavailable", "implementation")
            failures.append({"record_id": rows[-1]["record_id"], "model": meta["model"], "method": method,
                             "status": "unavailable", "failure_stage": "implementation", "reason": "no reliable implementation"})
    # summaries
    methods = [("proposed_thickness", "Proposed thickness-guided"), ("no_segmentation", "No segmentation"),
               ("l1_medial", "L1-medial skeleton (unavailable)"), ("rosa", "ROSA (unavailable)"),
               ("lccp", "LCCP"), ("region", "Normal region growing")]
    for state in ["closed", "open", "ALL"]:
        for code, label in methods:
            rr = [r for r in rows if r["method"] == code and (state == "ALL" or r["state"] == state)]
            vals = [float(r["signed_relative_error_pct"]) for r in rr if r["status"] == "ok" and r["signed_relative_error_pct"] != ""]
            summary_rows.append({"method": code, "method_label": label, "state": state, "n_expected": len(rr),
                                 "n_ok": len(vals), "n_failed": len(rr) - len(vals),
                                 "MARE_pct": full(np.mean(np.abs(vals))) if vals else "", "bias_pct": full(np.mean(vals)) if vals else "",
                                 "maxARE_pct": full(np.max(np.abs(vals))) if vals else "",
                                 "coverage": full(np.mean([float(r["coverage"]) for r in rr if r["coverage"] != ""])) if vals else "",
                                 "mean_core_seconds": full(np.mean([float(r["core_seconds"]) for r in rr if r["status"] == "ok" and r["core_seconds"] != ""])) if vals else ""})
    write_csv("method_summary.csv", summary_rows)
    # closed-open
    cop = []
    for meta in inputs:
        if meta["variant"] == "闭合": continue
        closed = next(x for x in inputs if x["family"] == meta["family"] and x["variant"] == "闭合")
        for code, label in methods:
            ce = next((r for r in rows if r["model"] == closed["model"] and r["method"] == code and r["status"] == "ok"), None)
            oe = next((r for r in rows if r["model"] == meta["model"] and r["method"] == code and r["status"] == "ok"), None)
            cop.append({"family": meta["family"], "model": meta["model"], "method": code,
                        "closed_error_pct": ce["signed_relative_error_pct"] if ce else "",
                        "open_error_pct": oe["signed_relative_error_pct"] if oe else "",
                        "abs_error_change_pp": full(abs(float(oe["signed_relative_error_pct"])) - abs(float(ce["signed_relative_error_pct"]))) if ce and oe else "",
                        "closed_status": ce["status"] if ce else "unavailable", "open_status": oe["status"] if oe else "unavailable"})
    write_csv("closed_open_paired_comparison.csv", cop)
    write_csv("failure_records.csv", failures)
    write_csv("attempt_history.csv", attempts)
    # method manifest
    write_json("method_implementation_manifest.json", {
        "proposed_thickness": {"status": "implemented", "source": "program_v5_closure.py", "sha256": program_sha,
                               "paper": "current method", "entry": "segment_in_memory + calculate_part", "modified": False},
        "no_segmentation": {"status": "implemented", "source": "program_v5_closure.calculate_part", "sha256": program_sha,
                            "note": "all points as one part; no segmentation", "modified": False},
        "l1_medial": {"status": "unavailable", "paper": "Huang et al., L1-Medial Skeleton of Point Cloud, SIGGRAPH 2013",
                      "code": "no reliable implementation found; not substituted", "run": False},
        "rosa": {"status": "unavailable", "paper": "ROSA line of work; no verified implementation found",
                 "code": "no reliable implementation found; not substituted", "run": False},
        "lccp": {"status": "implemented", "library": "PCL 1.12.1 LCCPSegmentation", "source": "segment_tool.cpp",
                 "executable_sha256": tool_sha, "color_importance": 0.0, "parameters": {"voxel": 0.02, "seed": 0.10, "normal_radius": 0.03,
                 "min_size": 100, "concavity_deg": 10, "k_factor": 1}},
        "region": {"status": "implemented", "library": "PCL 1.12.1 RegionGrowing", "source": "segment_tool.cpp",
                   "executable_sha256": tool_sha, "parameters": {"normal_radius": 0.03, "neighbors": 30, "smoothness_deg": 3,
                   "curvature": 1.0, "min_size": 100}}})
    validation = {"inputs": len(inputs), "planned_runs": 48, "actual_method_runs": sum(1 for r in rows if r["status"] != "unavailable"),
                  "unavailable_runs": sum(1 for r in rows if r["status"] == "unavailable"),
                  "input_hashes_match": all(sha(m["input_path"]) == m["input_sha256"] for m in inputs),
                  "program_sha256": program_sha, "tool_sha256": tool_sha,
                  "methods": {c: {"n_ok": sum(1 for r in rows if r["method"] == c and r["status"] == "ok"),
                                  "n_total": sum(1 for r in rows if r["method"] == c)} for c, _ in methods},
                  "failed_checks": []}
    write_json("validation_checks.json", validation)
    report(rows, summary_rows, cop, failures, inputs, validation)


def report(rows, summary, cop, failures, inputs, validation):
    lines = ["# 09 分割策略对体积测量结果的影响：测试报告", "",
             "- 实验目录：`%s`" % EXP,
             "- 输入：%d 个原始 PCD（4 个 family × 闭合/全部末端开口）" % len(inputs),
             "- 冻结体积函数：`program_v5_closure.calculate_part`；程序 SHA256 `%s`。" % program_sha,
             "- 六种配置中的 L1-medial 与 ROSA：**未实现/不可运行**；未用 PCA 中心线、聚类或 MSTM 冒充。", "",
             "## 1. 完成情况", "",
             "- 计划 48 个结果；实际运行 **%d** 个（proposed/no segmentation/LCCP/region），**%d** 个 unavailable。" % (validation["actual_method_runs"], validation["unavailable_runs"]),
             "- 输入为 8 个原始 PCD；未使用中间部件 PCD；未重用旧结果。",
             "- 体积函数统一为 `calculate_part`；总为未舍入部件体积求和。", "",
             "## 2. 方法汇总", "",
             "| 方法 | 状态 | n_ok | MARE % | maxARE % |", "|---|---|---:|---:|---:|"]
    for r in summary:
        if r["state"] == "ALL":
            lines.append("| %s | %s | %s | %s | %s |" % (r["method_label"], "unavailable" if not r["n_ok"] else "implemented", r["n_ok"], r["MARE_pct"], r["maxARE_pct"]))
    lines += ["", "## 3. 闭合/开口", "",
              "| method | closed n_ok/MARE | open n_ok/MARE |", "|---|---:|---:|"]
    for code, label in [("proposed_thickness", "Proposed"), ("no_segmentation", "No segmentation"), ("lccp", "LCCP"), ("region", "Region growing")]:
        c = next(x for x in summary if x["method"] == code and x["state"] == "closed")
        o = next(x for x in summary if x["method"] == code and x["state"] == "open")
        lines.append("| %s | %s / %s | %s / %s |" % (label, c["n_ok"], c["MARE_pct"], o["n_ok"], o["MARE_pct"]))
    lines += ["", "## 4. 失败与不可用", ""]
    for f in failures:
        lines.append("- %s / %s：%s（%s）" % (f["model"], f["method"], f["status"], f["reason"][:160]))
    lines += ["", "## 5. 诊断与限制", "",
              "- LCCP/region 输出为表面片级标签；U 未分配点保留为 -1，任何 incomplete 结果不计算总体积。",
              "- 没有独立部件真值；不报告分割 IoU/准确率。",
              "- 颜色未参与分割（LCCP color importance=0）；没有使用源 OBJ/参考体积/人工分支标签。",
              "- 单次运行；不比较速度倍数；未做统计显著性检验。", ""]
    with open(os.path.join(EXP, "测试报告.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    shutil.copy2(os.path.join(EXP, "测试报告.md"), os.path.join(REPORT, "测试报告.md"))
    print("DONE", EXP, "rows", len(rows), "failures", len(failures), flush=True)


if __name__ == "__main__":
    main()
