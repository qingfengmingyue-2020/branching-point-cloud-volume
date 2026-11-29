from pathlib import Path
import sys,os,json,time,subprocess,shutil
from datetime import datetime
import run_open001_experiment as base

def main():
 source=Path(Path('density_active.txt').read_text(encoding='utf-8').strip())
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
 root=Path(r'E:\论文实验\04_密度对比补全五方法')/stamp
 for d in ['code','results','logs','report','plot_data']:(root/d).mkdir(parents=True)
 Path('density5_active.txt').write_text(str(root),encoding='utf-8')
 m=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
 m.update({'original_three_method_experiment':str(source),'timestamp':stamp,'root':str(root),
 'methods':['Proposed_section','PCA_2D_convex','Voxel_fill','Poisson_PCL','Convex_3D'],
 'supplement_methods':['Poisson_PCL','Convex_3D']})
 original=Path(r'E:\论文实验\01_非分支闭合基础对比\20261106_094630')
 runtime=Path(r'E:\paper_experiment_runtime')/('density5_'+stamp);runtime.mkdir()
 for name in ['poisson_batch.exe','poisson_batch.cpp']:
  shutil.copy2(original/'code'/name,root/'code'/name);shutil.copy2(original/'code'/name,runtime/name)
 m.update({'runtime':str(runtime),'poisson_exe':str(runtime/'poisson_batch.exe'),
 'poisson_exe_sha256':base.sha(runtime/'poisson_batch.exe'),
 'poisson_source_sha256':base.sha(runtime/'poisson_batch.cpp')})
 m['parameters'].update({'poisson_depth':8,'poisson_normal_radius_m':.02,'poisson_normal_threads':8,'poisson_normal_orientation':'centroid viewpoint, then flip all','poisson_parameters':'same compiled executable as original closed/open experiments; PCL constructor defaults'})
 shutil.copy2(source/'code/program_v5_closure.py',root/'code/program_v5_closure.py')
 shutil.copy2(source/'code/density_worker.py',root/'code/density_worker.py')
 shutil.copy2(__file__,root/'code'/Path(__file__).name)
 base.save(root/'manifest.json',m)
 results=json.loads((source/'results/analysis_bundle.json').read_text(encoding='utf-8'))['rows']
 for r in results:r['record_origin']='reused_original_120';r['result_directory']=str(source/f"results/{r['case_index']+1:02d}_{r['method']}")
 base.save(root/'results/all_results.json',results)
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'})
 for case,e in enumerate(m['inputs']):
  assert base.sha(e['path'])==e['sha256']
  for method in m['supplement_methods']:
   key=f'{case+1:02d}_{method}';print('START',key,e['name'],e['voxel_m'],e['state'],flush=True)
   try:
    with (root/'logs'/f'{key}.log').open('w',encoding='utf-8') as log:
     p=subprocess.run([sys.executable,'-u',str(root/'code/density_worker.py'),str(root),str(case),method],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2100)
    row=json.loads((root/'results'/key/'result.json').read_text(encoding='utf-8'))
   except Exception as exc:row={'model':e['name'],'method':method,'status':'failed','error':str(exc)}
   row.update({'case_index':case,'voxel_m':e['voxel_m'],'state':e['state'],'record_origin':'new_supplement','result_directory':str(root/'results'/key)})
   results.append(row);base.save(root/'results/all_results.json',results)
   base.save(root/'progress.json',{'complete':False,'completed_new':len(results)-120,'total_new':80,'combined':len(results),'latest':row})
   print('DONE',len(results)-120,row['status'],row.get('absolute_relative_error_pct'),flush=True)
 assert all(base.sha(e['path'])==e['sha256'] for e in m['inputs'])
 base.save(root/'progress.json',{'complete':True,'completed_new':80,'combined':200,'failed':sum(r['status']=='failed' for r in results),'warnings':sum(r['status']=='diagnostic_warning' for r in results)})
 print('ALL_COMPLETE',root,flush=True)
if __name__=='__main__':main()
