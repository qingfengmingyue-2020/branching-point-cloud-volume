# -*- coding: utf-8 -*-
"""Run 24 noisy jobs and add four reused noise-free baselines."""
import os,csv,json,importlib.util,random
import numpy as np
ROOT=r"E:\论文实验\25_噪声敏感性实验\20261108_111500"; P05=r"G:\deepseek做多分支点云体积计算\program_v5_closure.py"; BASE24=r"E:\论文实验\24_尺度敏感性实验\20261108_103000"
PARAMS={'THICKNESS':0.02,'D_SHORT':0.005,'TOP_BAND_WIDTH':0.01,'WORKING_VOXEL':0.025,'DETAIL_VOXEL':0.0125,'ROOT_SAFETY_MARGIN_M':0.015,'RECURSIVE_MIN_LENGTH_M':0.12,'SURFACE_CLOSURE_VOXEL':0.03}

def run(rec,level):
 spec=importlib.util.spec_from_file_location('P',P05);P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
 P.AREA_METHOD='component_radial_fit';P.GUARD_OPEN_COMPONENTS=True;P.ENABLE_SURFACE_CLOSURE_GATE=False;P.OPEN_VIEWER=False
 for k,v in PARAMS.items():setattr(P,k,v)
 P.validate_parameters();P.validate_segmentation_parameters();random.seed(0);np.random.seed(0)
 pts=P.read_points(rec['pcd_path']);st=__import__('time').perf_counter();lab=st2=None
 try:
  labels,events,seg=P.segment_in_memory(pts);seg_s=__import__('time').perf_counter()-st;uniq=sorted(int(x) for x in np.unique(labels));total=0.;vs=0.;parts=[]
  out=os.path.join(ROOT,'results',f"{rec['input_id']}_{level}_seed{rec['seed']}" if level!='none' else f"{rec['input_id']}_none");os.makedirs(out,exist_ok=True);np.save(os.path.join(out,'labels.npy'),labels)
  for l in uniq:
   ids=np.flatnonzero(labels==l);t=__import__('time').perf_counter();r=P.calculate_part(pts[ids]);vs+=__import__('time').perf_counter()-t;total+=float(r['volume_m3']);parts.append({'label':l,'points':len(ids),'volume_m3':float(r['volume_m3'])})
  ref=float(rec['reference_volume_m3']);err=100*(total-ref)/ref
  result={'input_id':rec['input_id'],'geometry':rec['geometry'],'variant':rec['variant'],'level':level,'seed':rec['seed'],'sigma_mm':rec.get('sigma_mm',0.0),'reference_volume_m3':ref,'estimated_volume_m3':total,'signed_error_pct':err,'ARE_pct':abs(err),'parts':len(uniq),'coverage':1.0,'segmentation_s':seg_s,'volume_s':vs,'total_s':seg_s+vs,'status':'ok','parts_detail':parts}
  json.dump(result,open(os.path.join(out,'result.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2);print(json.dumps({k:result[k] for k in ['input_id','level','seed','ARE_pct','parts','status']},ensure_ascii=False),flush=True);return result
 except Exception as e:
  import traceback;msg=traceback.format_exc();out=os.path.join(ROOT,'results',f"{rec['input_id']}_{level}_seed{rec['seed']}" if level!='none' else f"{rec['input_id']}_none");os.makedirs(out,exist_ok=True);open(os.path.join(out,'error.txt'),'w',encoding='utf-8').write(msg);result={'input_id':rec['input_id'],'geometry':rec['geometry'],'variant':rec['variant'],'level':level,'seed':rec['seed'],'sigma_mm':rec.get('sigma_mm',0.0),'reference_volume_m3':rec['reference_volume_m3'],'estimated_volume_m3':None,'signed_error_pct':None,'ARE_pct':None,'parts':None,'coverage':None,'segmentation_s':None,'volume_s':None,'total_s':None,'status':'failed','error':str(e)};json.dump(result,open(os.path.join(out,'result.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2);print('FAILED',rec['input_id'],level,rec['seed'],e,flush=True);return result

def main():
 ins=list(csv.DictReader(open(os.path.join(ROOT,'input_manifest.csv'),encoding='utf-8-sig')));noise=list(csv.DictReader(open(os.path.join(ROOT,'noise_manifest.csv'),encoding='utf-8-sig')));b24=list(csv.DictReader(open(os.path.join(BASE24,'run_results.csv'),encoding='utf-8-sig')));rows=[]
 for r in ins:
  b=next(x for x in b24 if x['input_id']==r['input_id'] and x['policy']=='baseline');rows.append({'input_id':r['input_id'],'geometry':r['geometry'],'variant':r['variant'],'level':'none','seed':0,'sigma_mm':0.0,'reference_volume_m3':float(r['reference_volume_m3']),'estimated_volume_m3':float(b['estimated_volume_m3']),'signed_error_pct':float(b['signed_error_pct']),'ARE_pct':float(b['ARE_pct']),'parts':int(b['parts']),'coverage':float(b['coverage']),'segmentation_s':float(b['segmentation_s']),'volume_s':float(b['volume_s']),'total_s':float(b['total_s']),'status':b['status'],'source':'reused_24_baseline'})
 refs={x['input_id']:float(x['reference_volume_m3']) for x in ins}
 for r in noise:
  r['reference_volume_m3']=refs[r['input_id']];rows.append(run(r,r['level']))
 with open(os.path.join(ROOT,'run_results.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['input_id','geometry','variant','level','seed','sigma_mm','reference_volume_m3','estimated_volume_m3','signed_error_pct','ARE_pct','parts','coverage','segmentation_s','volume_s','total_s','status','source']);w.writeheader()
  for r in rows:w.writerow({k:r.get(k,'') for k in w.fieldnames})
 # summary
 summary=[]
 for i in ins:
  rr=[r for r in rows if r['input_id']==i['input_id']];base=next(r for r in rr if r['level']=='none');
  for lev in ['mild','strong']:
   vals=[r for r in rr if r['level']==lev];ok=[r for r in vals if r['status']=='ok'];ares=[float(x['ARE_pct']) for x in ok];parts=[int(x['parts']) for x in ok]
   summary.append({'input_id':i['input_id'],'geometry':i['geometry'],'variant':i['variant'],'level':lev,'n_success':len(ok),'n_total':len(vals),'ARE_mean_pct':float(np.mean(ares)) if ares else '', 'ARE_min_pct':float(min(ares)) if ares else '', 'ARE_max_pct':float(max(ares)) if ares else '', 'parts_mean':float(np.mean(parts)) if parts else '', 'parts_min':min(parts) if parts else '', 'parts_max':max(parts) if parts else ''})
 with open(os.path.join(ROOT,'noise_summary.csv'),'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 print('DONE')
if __name__=='__main__':main()
