# -*- coding: utf-8 -*-
"""Stanford six-method: Proposed full pipeline for one normalized cloud."""
import os,sys,json,time,hashlib,shutil,importlib.util,csv
import numpy as np,open3d as o3d

ROOT=r"E:\论文实验\19_Stanford归一化点云六方法测试\20261107_121500"
P05=r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"
idx=int(sys.argv[1]) if len(sys.argv)>1 else 0
meta=json.load(open(os.path.join(ROOT,"manifest.json"),encoding="utf-8"))["inputs"][idx]
name=meta["name"]; out=os.path.join(ROOT,"results","proposed",name); os.makedirs(out,exist_ok=True)
tmp=r"D:\stanford19_tmp"; os.makedirs(tmp,exist_ok=True)


def write_pcd(pts,cols,final):
 t=os.path.join(tmp,hashlib.sha1(final.encode()).hexdigest()[:12]+".pcd")
 p=o3d.geometry.PointCloud();p.points=o3d.utility.Vector3dVector(pts);p.colors=o3d.utility.Vector3dVector(cols)
 if not o3d.io.write_point_cloud(t,p,write_ascii=False,compressed=False):raise RuntimeError("write pcd")
 os.makedirs(os.path.dirname(final),exist_ok=True);shutil.copy2(t,final)


def main():
 spec=importlib.util.spec_from_file_location("P19",P05);P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
 for k,v in {"THICKNESS":0.02,"D_SHORT":0.005,"TOP_BAND_WIDTH":0.01,"AREA_METHOD":"component_radial_fit","GUARD_OPEN_COMPONENTS":True,"ANGULAR_BINS":180,"MIN_SLICE_POINTS":12,"MIN_REGION_FRACTION":0.004,"EXPAND_SPARSE_INTERIOR":True,"FIT_MIN_POINTS":8,"FIT_MAX_REL_RESIDUAL":0.03}.items():setattr(P,k,v)
 P.ENABLE_SURFACE_CLOSURE_GATE=False;P.OPEN_VIEWER=False;P.SAVE_ALL_SLICES=False;P.RADIUS_VALUE=15.0;P.END_LAYERS=2;P.MIN_POINTS_ALPHA=500
 P.validate_parameters();P.validate_segmentation_parameters()
 try:
  pts=P.read_points(meta["input_path"]);st=time.perf_counter();labels,events,seg=P.segment_in_memory(pts);seg_s=time.perf_counter()-st
  np.save(os.path.join(out,"labels.npy"),labels);np.save(os.path.join(out,"original_indices.npy"),np.arange(len(pts),dtype=np.int64))
  json.dump(seg,open(os.path.join(out,"segmentation_diagnostics.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
  json.dump(events,open(os.path.join(out,"events.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2,default=str)
  pal=np.array([[43,123,186],[217,83,79],[92,184,92],[240,173,78],[148,103,189],[23,190,207],[255,127,14],[127,127,127],[188,189,34],[227,119,194],[140,86,75],[196,156,148],[199,199,199],[31,119,180]],float)/255
  uniq=[int(x) for x in np.unique(labels)];cols=np.zeros((len(pts),3))
  for j,l in enumerate(uniq):cols[labels==l]=pal[j%len(pal)]
  write_pcd(pts,cols,os.path.join(out,"segmentation_overview.pcd"))
  pd=os.path.join(out,"parts");os.makedirs(pd,exist_ok=True);layers_all={};part_info=[];total=0.;vol_s=0.;transforms={}
  for j,l in enumerate(uniq):
   ids=np.flatnonzero(labels==l);write_pcd(pts[ids],np.tile(cols[ids[0]],(len(ids),1)),os.path.join(pd,"part_%03d.pcd"%j))
   if len(ids)<6:raise RuntimeError("part <6")
   t=time.perf_counter();r=P.calculate_part(pts[ids]);vol_s+=time.perf_counter()-t;total+=float(r["volume_m3"]);layers_all[str(j)]=[];transforms[str(j)]=np.asarray(r["transform"]).tolist()
   for li,layer in enumerate(r["layers"]):
    d=dict(layer);d["source_global_indices"]=np.asarray(ids)[np.asarray(r["source_indices"][li],dtype=int)].tolist();d["source_global_count"]=len(d["source_global_indices"]);layers_all[str(j)].append(d)
   np.savez_compressed(os.path.join(out,"slices_part_%03d.npz"%j),source_global_indices=np.concatenate([np.asarray(ids)[np.asarray(x,dtype=int)] for x in r["source_indices"]]) if r["source_indices"] else np.array([],int),layer_offsets=np.cumsum([0]+[len(x) for x in r["source_indices"]]),positions_m=np.asarray(r["positions"]),transform=np.asarray(r["transform"]))
   part_info.append({"label":j,"point_count":len(ids),"volume_m3":float(r["volume_m3"]),"slice_count":len(r["layers"])})
  json.dump(layers_all,open(os.path.join(out,"layers.json"),"w",encoding="utf-8"),ensure_ascii=False)
  with open(os.path.join(out,"part_map.csv"),"w",encoding="utf-8-sig",newline="") as f:
   w=csv.writer(f);w.writerow(["label","part","point_count","color_hex"])
   for j,l in enumerate(uniq):w.writerow([j,"part_%03d.pcd"%j,len(labels==l),"#%02X%02X%02X"%tuple((pal[j%len(pal)]*255).astype(int))])
  ref=meta.get("reference_volume_m3");err=100*(total-ref)/ref if ref else None
  result={"method":"proposed","model":name,"input_sha256":meta["sha256"],"point_count":len(pts),"reference_volume_m3":ref,"reference_status":meta.get("reference_status"),"computed_volume_m3":total,"signed_relative_error_pct":err,"absolute_relative_error_pct":abs(err) if err is not None else None,"parts":len(uniq),"coverage":1.0,"segmentation_seconds":seg_s,"volume_seconds":vol_s,"total_core_seconds":seg_s+vol_s,"parts_detail":part_info,"status":"ok"}
  json.dump(result,open(os.path.join(out,"result.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2);print(result)
 except Exception as e:
  import traceback;msg=traceback.format_exc();open(os.path.join(out,"error.txt"),"w",encoding="utf-8").write(msg)
  json.dump({"method":"proposed","model":name,"status":"failed","error":str(e),"traceback":msg,"reference_volume_m3":meta.get("reference_volume_m3")},open(os.path.join(out,"result.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2);print("FAILED",name,e)


if __name__=="__main__":main()
