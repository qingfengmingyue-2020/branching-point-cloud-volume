# -*- coding: utf-8 -*-
"""Build five-method LBC comparison matrix and independent checks."""
import os, csv, json, hashlib
import numpy as np

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_193746"
HIST = r"E:\论文实验\09_分割策略统一对比\20261106_181800"
OLD = r"E:\论文实验\09_分割策略统一对比\20261106_175603"
LABELS = {"proposed_thickness": "Proposed thickness-guided", "no_segmentation": "No segmentation",
          "rosa": "ROSA skeleton-guided", "lccp": "LCCP", "lbc_skeleton_guided": "LBC skeleton-guided"}
METHODS = list(LABELS)
FAMILIES = ["01_Y形", "02_十字交叉型", "03_树状", "04_主根型"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def write_csv(name, rows):
    with open(os.path.join(EXP, name), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    inputs = list(csv.DictReader(open(os.path.join(OLD, "input_manifest.csv"), encoding="utf-8-sig", errors="replace")))
    hist = list(csv.DictReader(open(os.path.join(HIST, "run_results.csv"), encoding="utf-8-sig", errors="replace")))
    lbc = list(csv.DictReader(open(os.path.join(EXP, "lbc_run_results.csv"), encoding="utf-8-sig", errors="replace")))
    write_csv("input_manifest.csv", [{"model": r["model"], "family": r["family"], "variant": r["variant"], "input_path": r["input_path"],
                                      "input_sha256": r["input_sha256"], "reference_volume_m3": r["reference_volume_m3"],
                                      "point_count": r["point_count"]} for r in inputs])
    rows = []
    for r in hist:
        if r["method"] not in ("proposed_thickness", "no_segmentation", "rosa", "lccp"): continue
        rows.append({"record_id": "R%04d" % (len(rows) + 1), "model": r["model"], "family": r["family"], "variant": r["variant"],
                     "state": r["state"], "method": r["method"], "method_label": LABELS[r["method"]], "input_path": r["input_path"],
                     "input_sha256": r["input_sha256"], "reference_volume_m3": r["reference_volume_m3"],
                     "computed_volume_m3": r["computed_volume_m3"], "signed_relative_error_pct": r["signed_relative_error_pct"],
                     "absolute_relative_error_pct": r["absolute_relative_error_pct"], "parts": r["parts"], "coverage": r["coverage"],
                     "unassigned_points": r["unassigned_points"], "status": r["status"], "diagnostic_status": r["diagnostic_status"],
                     "segmentation_seconds": r["segmentation_seconds"], "volume_seconds": r["volume_seconds"],
                     "core_seconds": r["core_seconds"], "record_origin": "reused_verified_20261106_181800",
                     "notes": r.get("notes", ""), "raw_result_path": r["raw_result_path"]})
    for r in lbc:
        rows.append({"record_id": "R%04d" % (len(rows) + 1), "model": r["model"], "family": r["family"], "variant": r["variant"],
                     "state": r["state"], "method": "lbc_skeleton_guided", "method_label": LABELS["lbc_skeleton_guided"],
                     "input_path": r["input_path"], "input_sha256": r["input_sha256"], "reference_volume_m3": r["reference_volume_m3"],
                     "computed_volume_m3": r["computed_volume_m3"], "signed_relative_error_pct": r["signed_relative_error_pct"],
                     "absolute_relative_error_pct": r["absolute_relative_error_pct"], "parts": r["parts"], "coverage": r["coverage"],
                     "unassigned_points": r["unassigned_points"], "status": "ok", "diagnostic_status": "lbc_complete",
                     "segmentation_seconds": r["segmentation_seconds"], "volume_seconds": r["volume_seconds"],
                     "core_seconds": r["core_seconds"], "record_origin": "new_lbc_20261106_193746",
                     "notes": r["notes"], "raw_result_path": r["raw_result_path"]})
    write_csv("run_results.csv", rows)
    summary = []
    for state in ["closed", "open", "ALL"]:
        for m in METHODS:
            rr = [r for r in rows if r["method"] == m and (state == "ALL" or r["state"] == state)]
            vals = [float(r["signed_relative_error_pct"]) for r in rr if r["status"] == "ok"]
            cores = [float(r["core_seconds"]) for r in rr if r["status"] == "ok" and str(r["core_seconds"]).replace(".","",1).isdigit()]
            summary.append({"method": m, "method_label": LABELS[m], "state": state, "n_expected": len(rr), "n_ok": len(vals),
                            "n_failed": len(rr) - len(vals), "MARE_pct": repr(float(np.mean(np.abs(vals)))) if vals else "",
                            "bias_pct": repr(float(np.mean(vals))) if vals else "",
                            "maxARE_pct": repr(float(np.max(np.abs(vals)))) if vals else "",
                            "coverage": repr(float(np.mean([float(r["coverage"]) for r in rr]))) if vals else "",
                            "mean_core_seconds": repr(float(np.mean(cores))) if cores else ""})
    write_csv("method_summary.csv", summary)
    cop = []
    for fam in FAMILIES:
        for m in METHODS:
            ce = next((r for r in rows if r["family"] == fam and r["variant"] == "闭合" and r["method"] == m and r["status"] == "ok"), None)
            oe = next((r for r in rows if r["family"] == fam and r["variant"] == "全部末端开口" and r["method"] == m and r["status"] == "ok"), None)
            cop.append({"family": fam, "method": m, "closed_error_pct": ce["signed_relative_error_pct"] if ce else "",
                        "open_error_pct": oe["signed_relative_error_pct"] if oe else "",
                        "abs_change_pp": repr(abs(float(oe["signed_relative_error_pct"])) - abs(float(ce["signed_relative_error_pct"]))) if ce and oe else "",
                        "closed_status": "ok" if ce else "missing", "open_status": "ok" if oe else "missing"})
    write_csv("closed_open_paired_comparison.csv", cop)
    seg = []
    for r in rows:
        n = next(int(x["point_count"]) for x in inputs if x["model"] == r["model"])
        seg.append({"model": r["model"], "family": r["family"], "variant": r["variant"], "method": r["method"],
                    "status": r["status"], "point_count": n, "parts": r["parts"], "coverage": r["coverage"],
                    "unassigned_points": r["unassigned_points"], "diagnostic_status": r["diagnostic_status"]})
    write_csv("segmentation_comparison.csv", seg)
    # diagnostic records (not in numeric matrix)
    failures = []
    for r in hist:
        if r["method"] in ("l1_medial", "region") and r["status"] != "ok":
            failures.append({"record_id": "D%04d" % (len(failures) + 1), "model": r["model"], "method": r["method"],
                             "status": r["status"], "status_group": "unavailable" if r["status"] == "unavailable" else "incomplete",
                             "reason": r["notes"], "formal_numeric_comparison": False})
    write_csv("failure_records.csv", failures)
    # validation: labels, coordinates, parts, layers/trapezoid
    checks = []; max_layer_index = 0; max_integration = 0.0; max_volume = 0.0
    for r in rows:
        if r["method"] != "lbc_skeleton_guided": continue
        model = r["model"]; base = os.path.join(EXP, "segmentations", "lbc", model)
        pts = np.asarray(__import__("open3d").io.read_point_cloud(r["input_path"]).points)
        lab = np.load(os.path.join(base, "labels.npy"))
        layers = json.load(open(os.path.join(base, "layers.json"), encoding="utf-8"))
        ok_labels = len(lab) == len(pts) and int(lab.min()) >= 0 and len(lab) == int((np.bincount(lab)).sum())
        ok_parts = int((np.bincount(lab)).sum()) == len(pts)
        part_total = 0.0; part_trap = 0.0
        for key, ls in layers.items():
            areas = np.array([x["area_m2"] for x in ls]); dz = np.array([x["interval_to_next_m"] for x in ls[:-1]])
            trap = float(np.sum(0.5 * (areas[:-1] + areas[1:]) * dz))
            part_trap += trap
            part_total += float(sum(x["interval_volume_m3"] for x in ls))
            for x in ls:
                inds = x.get("source_global_indices", [])
                if inds:
                    max_layer_index = max(max_layer_index, max(inds))
                    if max(inds) >= len(pts): ok_labels = False
        diff = abs(part_total - float(r["computed_volume_m3"]))
        max_integration = max(max_integration, abs(part_trap - part_total)); max_volume = max(max_volume, diff)
        checks.append({"model": model, "labels_length_ok": ok_labels, "labels_sum_equals_points": ok_parts,
                       "part_volume_sum_diff_m3": diff, "trapezoid_vs_interval_diff_m3": abs(part_trap - part_total),
                       "global_index_max": int(max_layer_index)})
    validation = {"inputs": 8, "valid_five_method_rows": len(rows), "successful_runs": sum(1 for r in rows if r["status"] == "ok"),
                  "diagnostic_unavailable": sum(1 for x in failures if x["status_group"] == "unavailable"),
                  "diagnostic_incomplete": sum(1 for x in failures if x["status_group"] == "incomplete"),
                  "input_hashes_match": all(sha(r["input_path"]) == r["input_sha256"] for r in inputs),
                  "program_sha256": sha(r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"),
                  "lbc_label_checks": checks, "max_global_index_seen": max_layer_index,
                  "max_integration_diff_m3": max_integration, "max_part_sum_diff_m3": max_volume,
                  "failed_checks": [c for c in checks if not (c["labels_length_ok"] and c["labels_sum_equals_points"])]}
    json.dump(validation, open(os.path.join(EXP, "validation_checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("rows", len(rows), "failures", len(failures), "checks", len(checks), "maxint", max_integration, "maxvol", max_volume)


if __name__ == "__main__":
    main()
