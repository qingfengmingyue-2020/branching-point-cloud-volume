# -*- coding: utf-8 -*-
"""Run 20 scale-sensitivity jobs: proposed only, fixed vs scaled lengths."""
import os,csv,json,hashlib,time,importlib.util,random
import numpy as np

ROOT=r"E:\论文实验\24_尺度敏感性实验\20261108_103000"; P05=r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"
BASE={'THICKNESS':0.02,'D_SHORT':0.005,'TOP_BAND_WIDTH':0.01,'WORKING_VOXEL':0.025,'DETAIL_VOXEL':0.0125,'ROOT_SAFETY_MARGIN_M':0.015,'RECURSIVE_MIN_LENGTH_M':0.12,'SURFACE_CLOSURE_VOXEL':0.03}
inputs=list(csv.DictReader(open(os.path.join(ROOT,'input_manifest.csv'),encoding='utf-8-sig')))

def sh(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def run(rec,policy,s):
 spec=importlib.util.spec_from_file_location('P',P05);P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
 # mandatory fixed/flag settings
 P.AREA_METHOD='component_radial_fit';P.GUARD_OPEN_COMPONENTS=True;P.ENABLE_SURFACE_CLOSURE_GATE=False;P.OPEN_VIEWER=False
 params={}
 for k,v in BASE.items():
  val=v if policy in ('fixed','baseline') else v*s
  setattr(P,k,val);params[k]=val
 P.validate_parameters();P.validate_segmentation_parameters()
 random.seed(0);np.random.seed(0)
 pts=P.read_points(rec['pcd_path']);st=time.perf_counter()
 try:
  labels,events,seg=P.segment_in_memory(pts);seg_s=time.perf_counter()-st
  uniq=sorted(int(x) for x in np.unique(labels));total=0.;vol_s=0.;parts=[]
  out=os.path.join(ROOT,'results',f'{rec["input_id"]}_{rec["scale_s"]}_{policy}');os.makedirs(out,exist_ok=True);np.save(os.path.join(out,'labels.npy'),labels)
  for j,l in enumerate(uniq):
   ids=np.flatnonzero(labels==l);t=time.perf_counter();r=P.calculate_part(pts[ids]);vol_s+=time.perf_counter()-t;total+=float(r['volume_m3']);parts.append({'label':l,'points':len(ids),'volume_m3':float(r['volume_m3'])})
  ref=float(rec['reference_volume_m3']);err=100*(total-ref)/ref
  result={'input_id':rec['input_id'],'geometry':rec['geometry'],'variant':rec['variant'],'scale_s':float(rec['scale_s']),'policy':policy,'reference_volume_m3':ref,'estimated_volume_m3':total,'signed_error_pct':err,'ARE_pct':abs(err),'parts':len(uniq),'coverage':1.0,'segmentation_s':seg_s,'volume_s':vol_s,'total_s':seg_s+vol_s,'status':'ok','parameters':params,'seed':0}
  json.dump(result,open(os.path.join(out,'result.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2);print(json.dumps(result,ensure_ascii=False),flush=True)
  return result
 except Exception as e:
  import traceback;msg=traceback.format_exc();out=os.path.join(ROOT,'results',f'{rec["input_id"]}_{rec["scale_s"]}_{policy}');os.makedirs(out,exist_ok=True);open(os.path.join(out,'error.txt'),'w',encoding='utf-8').write(msg)
  result={'input_id':rec['input_id'],'geometry':rec['geometry'],'variant':rec['variant'],'scale_s':float(rec['scale_s']),'policy':policy,'reference_volume_m3':float(rec['reference_volume_m3']),'estimated_volume_m3':None,'signed_error_pct':None,'ARE_pct':None,'parts':None,'coverage':None,'segmentation_s':None,'volume_s':None,'total_s':None,'status':'failed','error':str(e),'parameters':params,'seed':0};json.dump(result,open(os.path.join(out,'result.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2);print('FAILED',rec['input_id'],policy,s,e,flush=True);return result

def main():
 rows=[];paramrows=[]
 for rec in inputs:
  s=float(rec['scale_s'])
  if s==1.0:
   r=run(rec,'baseline',1.0);rows.append(r)
   paramrows.append({'input_id':rec['input_id'],'variant':rec['variant'],'scale_s':1.0,'policy':'baseline','params':json.dumps(r['parameters'])})
  else:
   for pol in ['fixed','scaled']:
    r=run(rec,pol,s);rows.append(r);paramrows.append({'input_id':rec['input_id'],'variant':rec['variant'],'scale_s':s,'policy':pol,'params':json.dumps(r['parameters'])})
 with open(os.path.join(ROOT,'run_results.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['input_id','geometry','variant','scale_s','policy','reference_volume_m3','estimated_volume_m3','signed_error_pct','ARE_pct','parts','coverage','segmentation_s','volume_s','total_s','status']);w.writeheader()
  for r in rows:w.writerow({k:r.get(k) for k in w.fieldnames})
 with open(os.path.join(ROOT,'parameter_scaling_manifest.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['input_id','variant','scale_s','policy','params']);w.writeheader();w.writerows(paramrows)
 print('DONE')

if __name__=='__main__':main()
