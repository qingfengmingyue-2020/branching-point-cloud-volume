from pathlib import Path
from datetime import datetime
from decimal import Decimal, localcontext
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import time
import numpy as np

root=Path("E:/体积测量实测数据/2广场雕塑")
source=Path("E:/论文实验/01_非分支闭合基础对比/20261106_094630/code/program_v5_closure.py")
out=root/"本文方法_无分解计算"/datetime.now().strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
shutil.copy2(source,out/"program_v5_closure.py")
shutil.copy2(__file__,out/"run_sculptures.py")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def serial(value):
    if hasattr(value,"tolist"): return value.tolist()
    raise TypeError(type(value).__name__)

def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=serial),encoding="utf-8")

def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

spec=importlib.util.spec_from_file_location("column_frozen_volume",out/"program_v5_closure.py")
program=importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)
program.OPEN_VIEWER=False
program.ENABLE_SURFACE_CLOSURE_GATE=False
program.GUARD_OPEN_COMPONENTS=True
program.ALLOW_COMPONENT_BAND_EXPANSION=False
assert program.THICKNESS==.02 and program.D_SHORT==.005 and program.TOP_BAND_WIDTH==.01
parameters={
    "slice_spacing_m":program.THICKNESS,
    "projection_half_width_m":program.D_SHORT,
    "top_one_sided_band_m":program.TOP_BAND_WIDTH,
    "angular_bins":program.ANGULAR_BINS,
    "area_method":program.AREA_METHOD,
    "section_support_guard":True,
    "normal_balance_gate":False,
    "decomposition":False,
    "input_coordinates_assumed_meters":True,
    "points_downsampled":False,
    "program_source":str(source),
    "program_sha256":sha(source),
}
save(out/"parameters.json",parameters)
print("OUTPUT",out,flush=True)
summary=[]
for k in range(1,6):
    path=root/f"雕塑{k}.pcd"
    before=sha(path)
    points=program.read_points(path)
    assert points.ndim==2 and points.shape[1]==3 and np.isfinite(points).all()
    print("START",path.name,len(points),flush=True)
    start=time.perf_counter()
    result=program.calculate_part(points)
    elapsed=time.perf_counter()-start
    assert sha(path)==before
    positions=np.asarray(result["positions"])
    areas=np.asarray([r["area_m2"] for r in result["layers"]])
    independent=float(np.sum((areas[:-1]+areas[1:])*.5*np.diff(positions)))
    with localcontext() as ctx:
        ctx.prec=40
        decimal_integral=sum(
            (Decimal(str(a))+Decimal(str(b)))/2*(Decimal(str(t))-Decimal(str(s)))
            for s,t,a,b in zip(positions[:-1],positions[1:],areas[:-1],areas[1:])
        )
    volume=float(result["volume_m3"])
    assert np.isfinite(volume) and volume>0
    assert abs(independent-volume)<1e-12 and abs(float(decimal_integral)-volume)<1e-12
    case=out/f"Sculpture_{k}"
    case.mkdir()
    write_csv(case/"sections.csv",result["layers"])
    save(case/"frame.json",result["transform"])
    np.savez_compressed(case/"sections.npz",positions_m=positions,areas_m2=areas,
        band_point_counts=np.asarray([r["raw_point_count"] for r in result["layers"]]))
    used=np.unique(np.concatenate(result["source_indices"]))
    diagnostics={
        "warnings":result["warnings"],
        "area_route_counts":result["area_route_counts"],
        "sampling_distance_m":result["surface_sampling_distance_m"],
        "section_count":len(areas),
        "section_area_min_m2":float(areas.min()),
        "section_area_max_m2":float(areas.max()),
        "section_area_median_m2":float(np.median(areas)),
        "pca_axial_extent_m":float(positions[-1]-positions[0]),
        "empty_sections":int(sum(r["raw_point_count"]==0 for r in result["layers"])),
        "distinct_points_used_in_projection_bands":len(used),
        "independent_integral_m3":independent,
        "decimal_integral_m3":str(decimal_integral),
        "input_sha256":before,
    }
    save(case/"diagnostics.json",diagnostics)
    row={"model":f"Sculpture {k}","input_file":str(path),"input_sha256":before,
        "points":len(points),"components":1,"estimated_volume_m3":volume,
        "core_seconds":elapsed,"section_count":len(areas),
        "empty_sections":diagnostics["empty_sections"]}
    summary.append(row)
    save(case/"result.json",row)
    save(out/"results.json",summary)
    print("DONE",json.dumps(row,ensure_ascii=False),flush=True)
write_csv(out/"体积计算结果.csv",summary)
print("COMPLETE",out,flush=True)
