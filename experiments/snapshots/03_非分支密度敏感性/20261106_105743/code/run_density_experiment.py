from pathlib import Path
import os,sys,json,time,shutil,subprocess,traceback
from datetime import datetime
import run_open001_experiment as base

METHODS=['Proposed_section','PCA_2D_convex','Voxel_fill']
NAMES=base.NAMES
WIDTHS=[.001,.003,.005,.007,.009]
def launch():
 import numpy as np,scipy,open3d
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
 root=Path(r'E:\论文实验\03_非分支密度敏感性')/stamp
 for d in ['code','results','report','logs','plot_data']:(root/d).mkdir(parents=True)
 Path('density_active.txt').write_text(str(root),encoding='utf-8')
 for fn in [__file__,'run_open001_experiment.py','generate_open001_four.py']:shutil.copy2(fn,root/'code'/Path(fn).name)
 src=Path(r'E:\论文实验\01_非分支闭合基础对比\20261106_094630\code\program_v5_closure.py')
 shutil.copy2(src,root/'code/program_v5_closure.py')
 # Reuse the validated cap-provenance removal routine at each additional width.
 gen=Path('generate_open001_four.py').read_text(encoding='utf-8')
 opened={.001:Path(r'E:\论文实验\非分支开口点云')}
 for width in WIDTHS[1:]:
  tag=f'{width:.3f}';out=Path(r'E:\论文实验\非分支开口点云')/('密度'+tag+'_'+stamp)
  code=gen.replace('.001',tag).replace("if __name__=='__main__':main()",'')
  ns={'__name__':'density_cap_generator','__file__':str(root/'code/generate_open001_four.py')}
  exec(compile(code,'cap_generator','exec'),ns);ns['OUT']=out;ns['main']();opened[width]=out
 meta=json.loads(Path(r'E:\论文实验\非分支闭合点云\生成记录.json').read_text(encoding='utf-8'))
 inputs=[]
 for width in WIDTHS:
  om=json.loads((opened[width]/'模型参数.json').read_text(encoding='utf-8'))
  for name in NAMES:
   c=next(r for r in meta['models'] if r['name']==name and r['voxel_m']==width)
   o=next(r for r in om['models'] if r['name']==name)
   ci=len(inputs)
   for state,p,n,h in [('closed',Path(r'E:\论文实验\非分支闭合点云')/c['file'],c['point_count'],c['sha256']),('open',opened[width]/o['file'],o['point_count'],o['output_sha256'])]:
    assert base.sha(p)==h
    inputs.append({'name':name,'state':state,'voxel_m':width,'path':str(p),'point_count':n,'sha256':h,'reference_volume_m3':c['reference_volume_m3'],'closed_bounds_m':c['bounds_m'],'closed_case_index':ci,'opening_metadata':str(opened[width]/'模型参数.json')})
 # Adapt the previously validated worker: closed cases estimate PCA; paired open cases reuse it.
 worker=Path('run_open001_experiment.py').read_text(encoding='utf-8')
 worker=worker[:worker.index('def launch():')]
 worker=worker.replace("if method in ('Proposed_section','PCA_2D_convex'):","if entry['state']=='open' and method in ('Proposed_section','PCA_2D_convex'):")
 worker=worker.replace("closed=Path(manifest['closed_experiment'])","closed=root;pair_index=entry['closed_case_index']")
 worker=worker.replace("{int(case)+1:02d}_Proposed_section/frame.json","{pair_index+1:02d}_Proposed_section/frame.json").replace("{int(case)+1:02d}_Proposed_section/areas.npz","{pair_index+1:02d}_Proposed_section/areas.npz")
 worker+="\nif __name__=='__main__':worker(sys.argv[1],sys.argv[2],sys.argv[3])\n"
 (root/'code/density_worker.py').write_text(worker,encoding='utf-8')
 manifest={'timestamp':stamp,'inputs':inputs,'methods':METHODS,'program_sha256':base.sha(src),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'open3d':open3d.__version__,'parameters':{'section_spacing_m':.02,'band_half_width_m':.005,'top_band_m':.01,'angular_bins':180,'guard':True,'gate':False,'voxel_fill_m':.02},'segmentation':False,'protocol':'Closed PCA estimated separately at each density; open pair uses that closed frame and planes. Pair uses closed bbox voxel grid. Independent generated sampling realizations at five nominal voxel widths, not repeated seeds. One timing run; fixed-frame loading excluded for open cases. Input/output and external validation excluded.'}
 base.save(root/'manifest.json',manifest)
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'})
 results=[];total=len(inputs)*len(METHODS)
 for i,e in enumerate(inputs):
  for method in METHODS:
   key=f'{i+1:02d}_{method}';print('START',key,e['name'],e['voxel_m'],e['state'],flush=True)
   with (root/'logs'/f'{key}.log').open('w',encoding='utf-8') as log:
    p=subprocess.run([sys.executable,'-u',str(root/'code/density_worker.py'),str(root),str(i),method],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2100)
   rp=root/'results'/key/'result.json'
   row=json.loads(rp.read_text(encoding='utf-8')) if rp.exists() else {'model':e['name'],'method':method,'status':'failed','exit_code':p.returncode}
   row.update({'case_index':i,'state':e['state'],'voxel_m':e['voxel_m']});results.append(row)
   base.save(root/'results/all_results.json',results);base.save(root/'progress.json',{'complete':False,'completed':len(results),'total':total,'latest':row})
   print('DONE',len(results),row['status'],row.get('absolute_relative_error_pct'),flush=True)
 assert all(base.sha(e['path'])==e['sha256'] for e in inputs)
 base.save(root/'progress.json',{'complete':True,'completed':len(results),'total':total,'failed':sum(r['status']!='ok' for r in results)})
 print('ALL_COMPLETE',root,flush=True)
if __name__=='__main__':launch()
