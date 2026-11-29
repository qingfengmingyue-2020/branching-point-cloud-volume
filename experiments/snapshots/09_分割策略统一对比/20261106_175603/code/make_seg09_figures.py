# -*- coding: utf-8 -*-
"""Figures for segmentation-strategy comparison (English labels, PNG/PDF)."""
import os, csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = r"E:\论文实验\09_分割策略统一对比\20261106_175603"
FIG = os.path.join(EXP, "figures")
PAL = np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127]], dtype=np.float64) / 255.0


def read_xyz(path):
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline(); s = line.decode("ascii", "replace").strip()
            if not s or s.startswith("#"): continue
            p = s.split(); hdr[p[0].upper()] = p[1:]
            if p[0].upper() == "DATA": off = f.tell(); break
    n = int(hdr["POINTS"][0]); fields = hdr["FIELDS"]; sizes = [int(x) for x in hdr["SIZE"]]; types = hdr["TYPE"]
    counts = [int(x) for x in hdr.get("COUNT", ["1"] * len(fields))]
    kind = {"F": "f", "U": "u", "I": "i"}
    dt = np.dtype([(x, "<" + kind[t] + str(sz), (c,)) for x, sz, t, c in zip(fields, sizes, types, counts)])
    with open(path, "rb") as f:
        f.seek(off); a = np.fromfile(f, dt, count=n)
    return np.column_stack([a["x"][:, 0], a["y"][:, 0], a["z"][:, 0]])


def main():
    rows = list(csv.DictReader(open(os.path.join(EXP, "method_summary.csv"), encoding="utf-8-sig")))
    methods = ["proposed_thickness", "no_segmentation", "lccp", "region", "l1_medial", "rosa"]
    labels = {"proposed_thickness": "Proposed", "no_segmentation": "No segmentation", "lccp": "LCCP",
              "region": "Region growing", "l1_medial": "L1-medial", "rosa": "ROSA"}
    states = ["closed", "open"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    width = 0.35; x = np.arange(len(methods))
    for j, st in enumerate(states):
        vals = []
        for m in methods:
            r = next((x for x in rows if x["method"] == m and x["state"] == st), None)
            vals.append(float(r["MARE_pct"]) if r and r["MARE_pct"] != "" else np.nan)
        bars = ax.bar(x + (j - 0.5) * width, vals, width, label=st, color=["#2b7bba", "#d9534f"][j])
        for b, v in zip(bars, vals):
            if np.isnan(v): ax.text(b.get_x() + b.get_width() / 2, 0.5, "N/A", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([labels[m] for m in methods], rotation=20, ha="right")
    ax.set_ylabel("MARE (%)"); ax.set_title("Segmentation strategy vs volume error")
    ax.set_yscale("log"); ax.grid(axis="y", alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_are_by_method_state.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig1_are_by_method_state.pdf")); plt.close(fig)
    # overview for one closed Y case, display subsample only
    model = "01_Y形_零壁厚_闭合"
    input_path = next(r["input_path"] for r in csv.DictReader(open(os.path.join(EXP, "input_manifest.csv"), encoding="utf-8-sig")) if r["model"] == model)
    pts = read_xyz(input_path)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), squeeze=False)
    for ax, method in zip(axes[0], ["proposed_thickness", "no_segmentation", "lccp", "region"]):
        p = os.path.join(EXP, "segmentations", method, model, "labels.npy")
        if not os.path.exists(p):
            ax.text(.5, .5, "no labels", ha="center"); ax.axis("off"); continue
        lab = np.load(p)
        idx = np.arange(0, len(pts), max(1, len(pts) // 30000))
        cols = np.zeros((len(idx), 3))
        for i, v in enumerate(np.unique(lab[idx])):
            cols[lab[idx] == v] = PAL[i % len(PAL)] if v >= 0 else np.array([0, 0, 0])
        ax.scatter(pts[idx, 0], pts[idx, 2], s=0.5, c=cols)
        parts = len([v for v in np.unique(lab) if v >= 0])
        ax.set_title("%s\n%d parts (display subsample)" % (labels[method], parts), fontsize=8)
        ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)"); ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Segmentation overview, Y closed (display-only subsample; calculations use all points)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_segmentation_overview.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig2_segmentation_overview.pdf")); plt.close(fig)
    with open(os.path.join(FIG, "figure_data.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["figure", "method", "state", "value", "note"])
        for r in rows:
            if r["state"] == "ALL": w.writerow(["fig1", r["method"], r["state"], r["MARE_pct"], "MARE pct"])
        w.writerow(["fig2", "overview", "closed", "", "Y closed; display subsample only"])
    print("figures written", FIG)


if __name__ == "__main__":
    main()
