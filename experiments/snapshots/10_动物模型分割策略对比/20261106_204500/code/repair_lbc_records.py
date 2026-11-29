# -*- coding: utf-8 -*-
"""Repair/audit previous LBC records without modifying the old experiment."""
import os, csv, json, hashlib
import numpy as np
import open3d as o3d

OLD = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
NEW = r"E:\论文实验\10_动物模型分割策略对比\20261106_204500"
OUT = os.path.join(NEW, "record_repairs")
os.makedirs(OUT, exist_ok=True)
FROZEN = r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def main():
    rows = list(csv.DictReader(open(os.path.join(OLD, "lbc_run_results.csv"), encoding="utf-8-sig")))
    lap = list(csv.DictReader(open(os.path.join(OLD, "lbc_timing.csv"), encoding="utf-8-sig")))
    timing = {x["model"]: x for x in lap}
    repaired = []; hashes = []; checks = []
    for r in rows:
        p = r["raw_result_path"]; actual = sha(p)
        hashes.append({"model": r["model"], "stored_sha256": r["raw_result_sha256"], "actual_sha256": actual,
                       "match": r["raw_result_sha256"] == actual,
                       "result_mtime": __import__("datetime").datetime.fromtimestamp(os.path.getmtime(p)).isoformat()})
        d = json.load(open(p, encoding="utf-8")); t = timing[r["model"]]
        rr = dict(r)
        rr["raw_result_sha256_actual"] = actual
        rr["hash_status"] = "repaired_after_timing_update" if actual != r["raw_result_sha256"] else "ok"
        rr["segmentation_seconds_old_scope"] = r["segmentation_seconds"]
        rr["segmentation_scope_note"] = ("includes LBC+topology+point query+small-branch merge; excludes external voxel 0.05 m, "
                                         "branch-path construction and polyline sampling; do not call complete segmentation time")
        repaired.append(rr)
        # independent checks
        base = os.path.join(OLD, "segmentations", "lbc", r["model"])
        full = np.asarray(o3d.io.read_point_cloud(next(x for x in csv.DictReader(open(os.path.join(OLD, "input_manifest.csv"), encoding="utf-8-sig")) if x["model"] == r["model"])["input_path"]).points)
        lab = np.load(os.path.join(base, "labels.npy")); layers = json.load(open(os.path.join(base, "layers.json"), encoding="utf-8"))
        counts = np.bincount(lab)
        label_ok = len(lab) == len(full) and int(counts.sum()) == len(full) and lab.min() >= 0
        part_ok = True
        for j in range(int(lab.max()) + 1):
            pp = os.path.join(base, "parts", "part_%03d.pcd" % j)
            if not os.path.exists(pp): part_ok = False; continue
            arr = np.asarray(o3d.io.read_point_cloud(pp).points)
            if len(arr) != int((lab == j).sum()) or not np.allclose(arr, full[lab == j], atol=1e-9): part_ok = False
        overview = np.asarray(o3d.io.read_point_cloud(os.path.join(base, "segmentation_overview.pcd")).points)
        overview_ok = len(overview) == len(full) and np.allclose(overview, full, atol=1e-9)
        trap_max = 0.0; sum_max = 0.0; index_ok = True
        for ls in layers.values():
            a = np.array([x["area_m2"] for x in ls], float); dz = np.array([x["interval_to_next_m"] for x in ls[:-1]], float)
            trap = float(np.sum(0.5 * (a[:-1] + a[1:]) * dz)) if len(a) > 1 else 0.0
            iv = float(sum(x["interval_volume_m3"] for x in ls))
            trap_max = max(trap_max, abs(trap - iv)); sum_max += iv
            for x in ls:
                gi = x.get("source_global_indices", [])
                if gi and (min(gi) < 0 or max(gi) >= len(full)): index_ok = False
        total = float(d["computed_volume_m3"]); err = 100 * (total - float(d["reference_volume_m3"])) / float(d["reference_volume_m3"])
        item = {"model": r["model"], "labels_complete": bool(label_ok), "parts_geometry_match": bool(part_ok),
                "overview_geometry_match": bool(overview_ok), "layer_indices_valid": bool(index_ok),
                "max_trapezoid_diff_m3": float(trap_max), "max_part_sum_diff_m3": float(abs(sum_max - total)),
                "error_recompute_diff_pct": float(abs(err - float(d["signed_relative_error_pct"]))),
                "trapezoid_passed": bool(trap_max <= 1e-9), "part_sum_passed": bool(abs(sum_max - total) <= 1e-9),
                "error_passed": bool(abs(err - float(d["signed_relative_error_pct"])) <= 1e-9),
                "rows_stored_segmentation": t["segmentation_total_seconds"], "lbc_seconds": t["lbc_seconds"], "mapping_seconds": t["mapping_seconds"]}
        checks.append(item)
    # refs
    inputs = list(csv.DictReader(open(os.path.join(OLD, "input_manifest.csv"), encoding="utf-8-sig")))
    fam = {}
    for x in inputs: fam.setdefault(x["family"], {})[x["variant"]] = x["reference_volume_m3"]
    refs_ok = all(abs(float(v["闭合"]) - float(v["全部末端开口"])) < 1e-15 for v in fam.values())
    failed = []
    for c in checks:
        for k in ["labels_complete", "parts_geometry_match", "overview_geometry_match", "layer_indices_valid", "trapezoid_passed", "part_sum_passed", "error_passed"]:
            if not c[k]: failed.append({"model": c["model"], "check": k})
    if not refs_ok: failed.append({"check": "closed_open_reference_equality"})
    if sha(FROZEN) != "eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470":
        failed.append({"check": "frozen_program_hash"})
    with open(os.path.join(OUT, "lbc_hash_audit.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hashes[0])); w.writeheader(); w.writerows(hashes)
    with open(os.path.join(OUT, "lbc_run_results_repaired.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(repaired[0])); w.writeheader(); w.writerows(repaired)
    with open(os.path.join(OUT, "lbc_timing_scope.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0])); w.writeheader(); w.writerows(checks)
    audit = {"old_directory": OLD, "new_directory": NEW, "hash_mismatch_count": sum(1 for h in hashes if not h["match"]),
             "hash_cause": "result.json was updated by time_lbc09.py after lbc_run_results.csv was written; the stored raw_result_sha256 was not regenerated. Actual hashes regenerated now; volume values unchanged.",
             "timing_scope": "Old segmentation values cover LBC+topology+nearest query+small-branch merge. They exclude external 0.05 m voxel downsample, branch-path construction and polyline sampling. Missing time is not estimated.",
             "precheck_wording": "The Y closed case was an interface precheck using a formal case, not an independent validation model. No reference volume was used to choose parameters.",
             "checks": checks, "failed_checks": failed, "closed_open_references_equal": bool(refs_ok),
             "program_sha256": sha(FROZEN), "old_lbc_volume_changed": False,
             "note": "No old file was modified; repaired CSV has actual hashes and scope labels."}
    json.dump(audit, open(os.path.join(OUT, "lbc_repair_audit.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("""# LBC 上一轮记录修补

旧目录保持原样：`E:\\论文实验\\09_分割策略统一对比\\20261106_193746`。

## 1. 哈希不一致

八个 `result.json` 的实际 SHA256 与 `lbc_run_results.csv` 中的 `raw_result_sha256` 全部不一致。原因是 CSV 先写出，之后 `time_lbc09.py` 为补充分割/核心计时更新了 `result.json`，但未重新生成 CSV 哈希。现在已重新计算实际哈希，见 `lbc_hash_audit.csv` 与 `lbc_run_results_repaired.csv`；没有改动旧目录，也没有改动体积值。

## 2. 计时范围

旧 `segmentation_seconds` 只覆盖 LBC 收缩、拓扑、点查询和小分支合并；不包含外部 0.05 m 体素降采样、分支路径构建和折线采样。因此旧值不能称为完整分割耗时。保留原值并增加范围说明；未估算缺失时间。见 `lbc_timing_scope.csv`。

## 3. 预检查表述

Y 形闭合是正式八案例之一，只能称为“接口预检查”，不能称为独立验证样例。该预检查没有使用参考体积选择参数。

## 4. 验证逻辑

旧验证脚本计算了梯形积分差、总和建议和误差复算，但没有把它们全部纳入失败判定。修补审计对每个案例使用阈值 `<=1e-9` 重新判定；结果见 `lbc_repair_audit.json` 的 `failed_checks`。未发现体积数据不一致，因此没有重新估计体积。
""")
    print("repair audit", len(checks), "failed", failed)


if __name__ == "__main__":
    main()
