from pathlib import Path
from datetime import datetime
import sys,os,json,time,math,shutil,subprocess,traceback
import numpy as np
from run_branch_full_experiment import sha,save,csvwrite,read_raw,import_file

GROUPS={'step':[.01,.02,.03,.04,.05],'band':[.003,.005,.007,.009],'core':[.50,.56,.62,.68,.74]}
def worker(root,index):
 root=Path(root);m=json.loads((root/'manifest.json').read_text(encoding='utf-8'));e=m['inputs'][int(index)]
 P=import_file(root/'code/program_v5_closure.py','frozen_sensitivity')
 P.OPEN_VIEWER=False;P.ENABLE_SURFACE_CLOSURE_GATE=False;P.GUARD_OPEN_COMPONENTS=True;P.ALLOW_COMPONENT_BAND_EXPANSION=False
 original_pca=P.pca_transform;raw=read_raw(e['pcd_file']);points=np.column_stack([raw[k] for k in 'xyz']).astype(np.float64)
 assert sha(e['pcd_file'])==e['pcd_sha256']
 baseline=Path(e['output']);labels0=np.load(baseline/'分割标签与原始点索引.npz')['labels']
 events0=json.loads((baseline/'切割记录.json').read_text(encoding='utf-8'))
 frames={r['label']:json.loads((baseline/'部件分析'/r['name']/'部件计算记录.json').read_text(encoding='utf-8'))['transform'] for r in json.loads((baseline/'标签颜色对应表.json').read_text(encoding='utf-8'))}
 records=[]
 for group,values in GROUPS.items():
  for value in values:
   dest=root/'results'/f'{int(index)+1:02d}_{group}_{value:.3f}';dest.mkdir()
   P.THICKNESS=.02;P.D_SHORT=.005;P.CORE_FACTOR=.62
   row={'case':e['name'],'family':e['family'],'state':e['state'],'group':group,'value':value,'status':'failed','reference_volume_m3':e['reference_volume_m3'],'input_sha256':e['pcd_sha256'],'result_directory':str(dest)}
   try:
    if group=='step':P.THICKNESS=value
    elif group=='band':P.D_SHORT=value
    else:P.CORE_FACTOR=value
    P.validate_parameters();P.validate_segmentation_parameters()
    segtime=0.;seg=None
    if group=='core':
     P.pca_transform=original_pca;t=time.perf_counter();labels,events,seg=P.segment_in_memory(points);segtime=time.perf_counter()-t
     np.savez_compressed(dest/'labels.npz',labels=labels);save(dest/'segmentation.json',seg);save(dest/'cut_events.json',events)
    else:labels=labels0;events=events0
    entries=list(P.region_entries(labels,events,Path(e['pcd_file']),e['pcd_sha256']));parts=[];duration=segtime
    for entry,ids in entries:
     if len(ids)<6:raise ValueError('Part has fewer than six points')
     if group!='core':
      frame=frames[entry['label']]
      def fixed(q,frame=frame):return (q-np.asarray(frame['center']))@np.asarray(frame['frame_columns_uvn']),dict(frame)
      P.pca_transform=fixed
     else:P.pca_transform=original_pca
     t=time.perf_counter();r=P.calculate_part(points[ids]);duration+=time.perf_counter()-t
     part=dest/f"part_{entry['label']:02d}";part.mkdir()
     cols=['layer','s_m','raw_point_count','area_m2','area_route','guard_reason','interval_to_next_m','interval_volume_m3']
     csvwrite(part/'layers.csv',[{k:layer[k] for k in cols} for layer in r['layers']]);save(part/'frame.json',r['transform'])
     global_ids=[ids[ix] for ix in r['source_indices']];offsets=np.r_[0,np.cumsum([len(a) for a in global_ids])]
     np.savez_compressed(part/'slice_indices.npz',source_indices=np.concatenate(global_ids),index_offsets=offsets,positions=r['positions'])
     record={'label':entry['label'],'point_count':len(ids),'volume_m3':r['volume_m3'],'layers':len(r['layers']),'empty_layers':sum(a['raw_point_count']==0 for a in r['layers']),'sparse_layers':sum(a['raw_point_count']<12 for a in r['layers']),'fallback_layers':sum(a['area_route']=='global_fallback' for a in r['layers']),'warnings':r['warnings']}
     save(part/'result.json',record);parts.append(record)
    assert sum(r['point_count'] for r in parts)==len(points)
    volume=math.fsum(r['volume_m3'] for r in parts);assert math.isfinite(volume)
    row.update({'status':'computed_with_diagnostics','volume_m3':volume,'ARE_pct':100*abs(volume/e['reference_volume_m3']-1),'signed_error_pct':100*(volume/e['reference_volume_m3']-1),'parts':len(parts),'core_seconds':duration,'segmentation_seconds':segtime,'empty_layers':sum(r['empty_layers'] for r in parts),'sparse_layers':sum(r['sparse_layers'] for r in parts),'fallback_layers':sum(r['fallback_layers'] for r in parts),'parts_point_sum':len(points),'parts_records':parts,'parameters':{'step_m':P.THICKNESS,'band_m':P.D_SHORT,'top_band_m':P.TOP_BAND_WIDTH,'core_factor':P.CORE_FACTOR},'fixed_partition_and_pca':group!='core','baseline_partition_matches':bool(np.array_equal(labels,labels0)) if group=='core' and value==.62 else None})
   except Exception:row['error']=traceback.format_exc();print(row['error'],flush=True)
   save(dest/'result.json',row);records.append(row);save(root/f'case_{int(index)+1:02d}_results.json',records)
   print('DONE',e['name'],group,value,row['status'],row.get('ARE_pct'),flush=True)
 assert sha(e['pcd_file'])==e['pcd_sha256']
def main():
 source=Path(Path('branch_full_active.txt').read_text(encoding='utf-8').strip());base=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S');root=Path(r'E:\论文实验\07_多分支参数敏感性')/stamp
 for d in ['code','results','logs','report','plot_data']:(root/d).mkdir(parents=True)
 inputs=[{**e,'state':'Closed' if e['variant']=='闭合' else 'Open'} for e in base['inputs'] if e['family'].startswith(('03_','04_'))]
 assert len(inputs)==4
 for e in inputs:assert sha(e['pcd_file'])==e['pcd_sha256']
 for f in ['program_v5_closure.py']:shutil.copy2(source/'code'/f,root/'code'/f)
 shutil.copy2(__file__,root/'code'/Path(__file__).name);shutil.copy2('run_branch_full_experiment.py',root/'code/run_branch_full_experiment.py')
 save(root/'manifest.json',{'inputs':inputs,'groups':GROUPS,'default_values':{'step':.02,'band':.005,'core':.62},'frozen_program_sha256':sha(root/'code/program_v5_closure.py'),'baseline_source':str(source),'gate':False,'guard':True,'top_band_m':.01,'protocol':'One factor at a time, one execution per configuration. Step and band sweeps freeze baseline partition and saved component PCA frames, excluding their preparation costs. Core sweep reruns segmentation and per-part PCA/area/integration. Top band remains 0.01 m. No density-specific or model-specific tuning. All outcomes retained.'})
 Path('branch_sensitivity_active.txt').write_text(str(root),encoding='utf-8')
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','MPLBACKEND':'Agg'})
 allrows=[]
 for i,e in enumerate(inputs):
  print('START',i,e['name'],flush=True)
  with (root/'logs'/f'case_{i+1:02d}.log').open('w',encoding='utf-8') as log:
   p=subprocess.run([sys.executable,'-u',str(root/'code'/Path(__file__).name),'worker',str(root),str(i)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
  rp=root/f'case_{i+1:02d}_results.json'
  if rp.exists():allrows.extend(json.loads(rp.read_text(encoding='utf-8')))
  save(root/'results/all_results.json',allrows);save(root/'progress.json',{'complete':False,'records':len(allrows),'total':56,'completed_cases':i+1})
  print('CASE_DONE',i,len(allrows),'exit',p.returncode,flush=True)
 save(root/'progress.json',{'complete':len(allrows)==56,'records':len(allrows),'total':56,'failures':sum(r['status']=='failed' for r in allrows)})
 print('ALL_COMPLETE',root,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3])
 else:main()
