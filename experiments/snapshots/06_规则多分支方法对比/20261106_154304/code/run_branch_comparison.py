from pathlib import Path
import os,sys,json,subprocess,shutil,traceback
from datetime import datetime
import run_open001_experiment as B

def main():
 source=Path(Path('branch_full_active.txt').read_text(encoding='utf-8').strip())
 orig=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S');root=Path(r'E:\论文实验\06_规则多分支方法对比')/stamp
 for d in ['code','results','logs','report','plot_data']:(root/d).mkdir(parents=True)
 runtime=Path(r'E:\paper_experiment_runtime')/('branch_compare_'+stamp);runtime.mkdir()
 inputs=[]
 for e in orig['inputs']:
  assert B.sha(e['pcd_file'])==e['pcd_sha256']
  inputs.append({**e,'path':e['pcd_file'],'sha256':e['pcd_sha256'],'closed_bounds_m':e['bounds_m']})
 closed=Path(r'E:\论文实验\01_非分支闭合基础对比\20261106_094630')
 for name in ['poisson_batch.exe','poisson_batch.cpp']:
  shutil.copy2(closed/'code'/name,root/'code'/name);shutil.copy2(closed/'code'/name,runtime/name)
 shutil.copy2(source/'code/program_v5_closure.py',root/'code/program_v5_closure.py')
 assert B.sha(root/'code/program_v5_closure.py')==orig['program_sha256']
 worker=Path('run_open001_experiment.py').read_text(encoding='utf-8')
 worker=worker[:worker.index('def launch():')]
 start=worker.index(" if method in ('Proposed_section','PCA_2D_convex'):")
 end=worker.index(" row={'model':",start)
 worker=worker[:start]+worker[end:]
 worker=worker.replace("if method=='Proposed_section':","if method=='No_decomposition':")
 worker+="\nif __name__=='__main__':worker(sys.argv[1],sys.argv[2],sys.argv[3])\n"
 (root/'code/comparison_worker.py').write_text(worker,encoding='utf-8')
 shutil.copy2(__file__,root/'code'/Path(__file__).name)
 methods=['Full_pipeline','No_decomposition','PCA_2D_convex','Voxel_fill','Poisson_PCL','Convex_3D']
 m={'inputs':inputs,'full_pipeline_source':str(source),'program_sha256':orig['program_sha256'],'methods':methods,'poisson_exe':str(runtime/'poisson_batch.exe'),'poisson_exe_sha256':B.sha(runtime/'poisson_batch.exe'),'runtime':str(runtime),
 'protocol':'Full pipeline results reused unchanged. No-decomposition uses the identical calculate_part on all original points. It and PCA+2D hull independently estimate input PCA and planes, including open inputs; pair equality is checked. Voxel origin and extent use the paired closed geometry bounds. All parameters frozen; closure admission gate disabled; no tuning or repair.',
 'parameters':{'section_spacing_m':.02,'projection_half_width_m':.005,'top_band_m':.01,'angular_bins':180,'guard':True,'voxel_m':.02,'poisson_depth':8,'normal_radius_m':.02,'normal_threads':8,'normal_orientation':'centroid viewpoint then flip all'},
 'timing':'single executions in separate rounds; input read/export/plots excluded; frozen internal diagnostics included; full pipeline includes segmentation and all component calculate_part calls'}
 B.save(root/'manifest.json',m);Path('branch_compare_active.txt').write_text(str(root),encoding='utf-8')
 results=[]
 full=json.loads((source/'results.json').read_text(encoding='utf-8'))
 for i,r in enumerate(full):
  assert r['complete']
  results.append({'model':r['case'],'method':'Full_pipeline','case_index':i,'status':'ok_with_segmentation_diagnostics','points':r['point_count'],'reference_volume_m3':r['reference_volume_m3'],'volume_m3':r['volume_m3'],'absolute_relative_error_pct':r['absolute_relative_error_pct'],'signed_relative_error_pct':r['signed_relative_error_pct'],'core_seconds':r['core_seconds'],'input_sha256':r['input_sha256'],'result_directory':inputs[i]['output'],'record_origin':'reused_full_pipeline'})
 B.save(root/'results/all_results.json',results)
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'})
 for i,e in enumerate(inputs):
  for method in methods[1:]:
   key=f'{i+1:02d}_{method}';print('START',key,e['name'],flush=True)
   try:
    with (root/'logs'/f'{key}.log').open('w',encoding='utf-8') as log:
     proc=subprocess.run([sys.executable,'-u',str(root/'code/comparison_worker.py'),str(root),str(i),method],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2100)
    r=json.loads((root/'results'/key/'result.json').read_text(encoding='utf-8'))
   except Exception:r={'model':e['name'],'method':method,'status':'failed','error':traceback.format_exc()}
   r.update({'case_index':i,'result_directory':str(root/'results'/key),'record_origin':'new_comparison'})
   results.append(r);B.save(root/'results/all_results.json',results)
   B.save(root/'progress.json',{'complete':False,'completed_new':len(results)-8,'total_new':40,'latest':r})
   print('DONE',len(results)-8,r['status'],r.get('absolute_relative_error_pct'),flush=True)
 assert all(B.sha(e['path'])==e['sha256'] for e in inputs)
 B.save(root/'progress.json',{'complete':True,'completed_new':40,'records':48,'failed':sum(r['status']=='failed' for r in results),'poisson_warnings':sum(r['status']=='diagnostic_warning' for r in results)})
 print('ALL_COMPLETE',root,flush=True)
if __name__=='__main__':main()
