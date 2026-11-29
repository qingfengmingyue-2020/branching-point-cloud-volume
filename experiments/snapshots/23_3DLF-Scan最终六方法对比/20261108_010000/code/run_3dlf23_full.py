# -*- coding: utf-8 -*-
"""Proposed full pipeline for one resampled 3DLF-Scan cloud."""
import os,sys,json,time,hashlib,shutil,importlib.util,csv
import numpy as np,open3d as o3d

ROOT=r"E:\论文实验\23_3DLF-Scan最终六方法对比\20261108_010000"; name=sys.argv[1]
meta=next(r for r in json.load(open(os.path.join(ROOT,"manifest.json"),encoding="utf-8"))["inputs"] if r["name"]==name)
out=os.path.join(ROOT,"results","proposed",name);os.makedirs(out,exist_ok=True);tmp=r"D:\threeDLF21_tmp";os.makedirs(tmp,exist_ok=True)


def write_pcd(p,c,final):
 t=os.path.join(tmp,hashlib.sha1(final.encode()).hexdigest()[:12]+".pcd");pc=o3d.geometry.PointCloud();pc.points=o3d.utility.Vector3dVector(p);pc.colors=o3d.utility.Vector3dVector(c)
 if not o3d.io.write_point_cloud(t,pc,write_ascii=False,compressed=False):raise RuntimeError("write")
 os.makedirs(os.path.dirname(final),exist_ok=True);shutil.copy2(t,final)


def main():
 spec=importlib.util.spec_from_file_location("P21",os.path.join(ROOT,"code/program_v5_closure.py"));P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
 for k,v in {"THICKNESS":.02,"D_SHORT":.005,"TOP_BAND_WIDTH":.01,"AREA_METHOD":"component_radial_fit","GUARD_OPEN_COMPONENTS":True,"WORKING_VOXEL":.025,"DETAIL_VOXEL":.0125,"MIN_SLICE_POINTS":12,"ANGULAR_BINS":180,"MIN_REGION_FRACTION":.004,"EXPAND_SPARSE_INTERIOR":True,"FIT_MIN_POINTS":8,"FIT_MAX_REL_RESIDUAL":.03}.items():setattr(P,k,v)
 P.ENABLE_SURFACE_CLOSURE_GATE=False;P.OPEN_VIEWER=False;P.SAVE_ALL_SLICES=False
 try:
  pts=P.read_points(meta["path"]);st=time.perf_counter();labels,events,seg=P.segment_in_memory(pts);seg_s=time.perf_counter()-st
  np.save(os.path.join(out,"labels.npy"),labels);json.dump(seg,open(os.path.join(out,"segmentation_diagnostics.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2);json.dump(events,open(os.path.join(out,"events.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2,default=str)
  uniq=sorted(int(x) for x in np.unique(labels));pal=np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127],[188,189,34],[227,119,194],[140,86,75],[196,156,148],[199,199,199],[31,119,180]],float)/255;cols=np.zeros((len(pts),3))
  for j,l in enumerate(uniq):cols[labels==l]=pal[j%len(pal)]
  write_pcd(pts,cols,os.path.join(out,"segmentation_overview.pcd"))
  pd=os.path.join(out,"parts");os.makedirs(pd,exist_ok=True);layers_all={};total=0.;vol_s=0.;parts=[]
  for j,l in enumerate(uniq):
   ids=np.flatnonzero(labels==l);write_pcd(pts[ids],np.tile(cols[ids[0]],(len(ids),1)),os.path.join(pd,"part_%03d.pcd"%j))
   if len(ids)<6:raise RuntimeError("part <6")
   t=time.perf_counter();r=P.calculate_part(pts[ids]);vol_s+=time.perf_counter()-t;total+=float(r["volume_m3"]);layers_all[str(l)]=[]
   for li,layer in enumerate(r["layers"]):
    d=dict(layer);d["source_global_indices"]=np.asarray(ids)[np.asarray(r["source_indices"][li],dtype=int)].tolist();layers_all[str(l)].append(d)
   np.savez_compressed(os.path.join(out,"slices_part_%03d.npz"%j),source_global_indices=np.concatenate([np.asarray(ids)[np.asarray(x,dtype=int)] for x in r["source_indices"]]) if r["source_indices"] else np.array([],int),layer_offsets=np.cumsum([0]+[len(x) for x in r["source_indices"]]),positions=np.asarray(r["positions"]),transform=np.asarray(r["transform"]))
   parts.append({"label":l,"points":len(ids),"volume_m3":float(r["volume_m3"]),"layers":len(r["layers"])})
  json.dump(layers_all,open(os.path.join(out,"layers.json"),"w",encoding="utf-8"),ensure_ascii=False)
  ref=meta.get("reference_volume_m3");err=100*(total-ref)/ref if ref else None
  rec={"method":"proposed","model":name,"input_sha256":meta["sha256"],"point_count":len(pts),"reference_volume_m3":ref,"computed_volume_m3":total,"signed_relative_error_pct":err,"absolute_relative_error_pct":abs(err) if err is not None else None,"parts":len(uniq),"coverage":1.0,"segmentation_seconds":seg_s,"volume_seconds":vol_s,"total_core_seconds":seg_s+vol_s,"status":"ok","parts_detail":parts}
  json.dump(rec,open(os.path.join(out,"result.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2);print(json.dumps(rec,ensure_ascii=False))
 except Exception as e:
  import traceback;msg=traceback.format_exc();open(os.path.join(out,"error.txt"),"w",encoding="utf-8").write(msg);json.dump({"method":"proposed","model":name,"status":"failed","error":str(e),"traceback":msg},open(os.path.join(out,"result.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2);print("FAILED",name,e)


if __name__=="__main__":main()
