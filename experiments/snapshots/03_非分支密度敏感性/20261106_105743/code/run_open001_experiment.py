"""Four terminal-open 0.001-m clouds, paired closed-frame controls; frozen original estimator.
No segmentation or writes to the shared Volume directory. One timed run per cell.
"""
from pathlib import Path
import os,sys,json,time,hashlib,csv,subprocess,shutil,traceback,importlib.util,re
from datetime import datetime

METHODS=['Proposed_section','PCA_2D_convex','Voxel_fill','Poisson_PCL','Convex_3D']
NAMES=['圆柱','圆锥','弯管','单叶双曲面体']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def default(x):
 if hasattr(x,'tolist'):return x.tolist()
 raise TypeError(type(x).__name__)
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=default),encoding='utf-8')
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def csvwrite(path,rows):
 if not rows:return
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def worker(root,case,method):
 import numpy as np
 from scipy import ndimage
 from scipy.spatial import ConvexHull
 root=Path(root);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'));entry=manifest['inputs'][int(case)]
 out=root/'results'/f'{int(case)+1:02d}_{method}';out.mkdir()
 P=module(root/'code/program_v5_closure.py','frozen_program')
 P.OPEN_VIEWER=False;P.ENABLE_SURFACE_CLOSURE_GATE=False;P.GUARD_OPEN_COMPONENTS=True
 P.ALLOW_COMPONENT_BAND_EXPANSION=False
 if method in ('Proposed_section','PCA_2D_convex'):
  closed=Path(manifest['closed_experiment'])
  frame=json.loads((closed/f'results/{int(case)+1:02d}_Proposed_section/frame.json').read_text(encoding='utf-8'))
  fixed_positions=np.load(closed/f'results/{int(case)+1:02d}_Proposed_section/areas.npz')['positions'].copy()
  def paired_frame(q):
   return (q-np.asarray(frame['center']))@np.asarray(frame['frame_columns_uvn']),dict(frame)
  P.pca_transform=paired_frame
  P.slice_positions=lambda low,high,step:fixed_positions.copy()
 row={'model':entry['name'],'method':method,'status':'failed','input_sha256':entry['sha256'],
      'points':entry['point_count'],'reference_volume_m3':entry['reference_volume_m3']}
 try:
  if method=='Poisson_PCL':
   staged=Path(manifest['runtime'])/f'input_{case}.pcd';shutil.copyfile(entry['path'],staged)
   assert sha(staged)==entry['sha256']
   mesh=Path(manifest['runtime'])/f'mesh_{case}.ply'
   st=time.perf_counter();env=os.environ.copy();env['PATH']=r'D:\PCL\PCL 1.12.1\bin;D:\PCL\PCL 1.12.1\3rdParty\VTK\bin;'+env.get('PATH','')
   with (out/'poisson.log').open('w',encoding='utf-8') as log:
    proc=subprocess.run([manifest['poisson_exe'],str(staged),str(mesh)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
   log=(out/'poisson.log').read_text(encoding='utf-8',errors='replace')
   if proc.returncode:raise RuntimeError('Poisson exited '+str(proc.returncode))
   details=json.loads(next(l.split('RESULT_JSON ',1)[1] for l in log.splitlines() if l.startswith('RESULT_JSON ')))
   assert details['point_count']==entry['point_count'];volume=details['volume_m3'];elapsed=details['core_seconds'];load=details['read_seconds']
   details['process_wall_seconds']=time.perf_counter()-st
   shutil.copy2(mesh,out/'reconstructed.ply');details['mesh_sha256']=sha(out/'reconstructed.ply')
   if details['boundary_edges'] or details['nonmanifold_edges'] or details['inconsistent_edges']:
    row['status']='diagnostic_warning'
  else:
   st=time.perf_counter();points=P.read_points(entry['path']);load=time.perf_counter()-st
   assert len(points)==entry['point_count'] and np.isfinite(points).all()
   st=time.perf_counter()
   if method=='Proposed_section':
    result=P.calculate_part(points);volume=result['volume_m3'];elapsed=time.perf_counter()-st
    layers=result['layers'];csvwrite(out/'layers.csv',[{k:r[k] for k in ['layer','s_m','raw_point_count','area_m2','area_route','guard_reason','interval_to_next_m','interval_volume_m3']} for r in layers])
    save(out/'frame.json',result['transform'])
    np.savez_compressed(out/'areas.npz',positions=result['positions'],areas=[r['area_m2'] for r in layers],counts=[r['raw_point_count'] for r in layers])
    details={k:result[k] for k in ['warnings','nonzero_intervals','area_route_counts','surface_sampling_distance_m','candidate_unguarded_component_volume_m3']}
    details.update({'layers':len(layers),'empty_layers':sum(r['raw_point_count']==0 for r in layers),'sparse_layers':sum(r['raw_point_count']<12 for r in layers),'fallback_layers':sum(r['area_route']=='global_fallback' for r in layers)})
   elif method=='PCA_2D_convex':
    local,frame=P.pca_transform(points);z=local[:,2];pos=P.slice_positions(float(z.min()),float(z.max()),P.THICKNESS)
    order=np.argsort(z,kind='stable');zs=z[order];areas=[];counts=[];layers=[]
    for i,position in enumerate(pos):
     top=i==len(pos)-1;width=P.TOP_BAND_WIDTH if top else P.D_SHORT
     a=np.searchsorted(zs,position-width,side='left');b=np.searchsorted(zs,position if top else position+width,side='right' if top else 'left')
     ids=np.sort(order[a:b]);xy=local[ids,:2];count=len(xy)
     if count<3:area=0.;flag='fewer_than_three_points'
     else:
      from scipy.spatial import QhullError
      try:area=float(ConvexHull(xy).volume);flag=''
      except QhullError:area=0.;flag='degenerate_section'
     areas.append(area);counts.append(count);layers.append({'layer':i+1,'s_m':float(position),'raw_point_count':count,'area_m2':area,'flag':flag})
    volume,intervals=P.integrate(pos,areas);elapsed=time.perf_counter()-st
    csvwrite(out/'layers.csv',layers);save(out/'frame.json',frame);np.savez_compressed(out/'areas.npz',positions=pos,areas=areas,counts=counts)
    details={'layers':len(layers),'empty_layers':sum(c==0 for c in counts),'sparse_layers':sum(c<12 for c in counts),'degenerate_layers':sum(bool(r['flag']) for r in layers),'integration':'actual-position trapezoidal'}
   elif method=='Voxel_fill':
    h=.02;lo=np.asarray(entry['closed_bounds_m'][0]);shape=np.floor((np.asarray(entry['closed_bounds_m'][1])-lo)/h).astype(np.int64)+1
    ids=np.minimum(np.floor((points-lo)/h).astype(np.int64),shape-1);surface=np.zeros(tuple(shape),bool);surface[tuple(ids.T)]=True
    filled=ndimage.binary_fill_holes(surface);ns=int(surface.sum());nf=int(filled.sum());volume=float(nf-.5*ns)*h**3;elapsed=time.perf_counter()-st
    details={'voxel_m':h,'grid_shape':shape,'surface_voxels':ns,'filled_voxels':nf,'raw_filled_volume_m3':nf*h**3,'boundary_correction':'minus half the surface voxel count','interior_found':nf>ns}
   elif method=='Convex_3D':
    hull=ConvexHull(points);volume=float(hull.volume);elapsed=time.perf_counter()-st
    details={'hull_vertices':len(hull.vertices),'hull_triangles':len(hull.simplices),'qhull_options':'SciPy defaults; full original points'}
   else:raise ValueError(method)
  assert np.isfinite(volume) and volume>0
  error=100*(volume-entry['reference_volume_m3'])/entry['reference_volume_m3']
  row.update({'status':'ok' if row['status']=='failed' else row['status'],'volume_m3':volume,'signed_relative_error_pct':error,'absolute_relative_error_pct':abs(error),'core_seconds':elapsed,'read_seconds':load})
  save(out/'details.json',details)
 except Exception:
  row['error']=traceback.format_exc();print(row['error'],flush=True)
 save(out/'result.json',row);print('RESULT',json.dumps(row,ensure_ascii=True),flush=True)

def launch():
 import numpy,scipy,open3d,platform
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S');root=Path(r'E:\论文实验\02_非分支端部开口对比')/stamp
 for d in ('code','results','logs','report','tables'): (root/d).mkdir(parents=True,exist_ok=True)
 runtime=Path(r'E:\paper_experiment_runtime')/('open001_'+stamp);runtime.mkdir(parents=True)
 closed=Path(r'E:\论文实验\01_非分支闭合基础对比\20261106_094630')
 original=closed/'code/program_v5_closure.py'
 shutil.copy2(original,root/'code/program_v5_closure.py');shutil.copy2(__file__,root/'code'/Path(__file__).name)
 for filename in ('poisson_batch.cpp','poisson_batch.exe','pcltest_release.props','poisson_batch_release.vcxproj'):
  shutil.copy2(closed/'code'/filename,root/'code'/filename)
 exe=runtime/'poisson_batch.exe';shutil.copy2(closed/'code/poisson_batch.exe',exe)
 shutil.copy2(closed/'code/poisson_batch.cpp',runtime/'poisson_batch.cpp')
 data=Path(r'E:\论文实验\非分支开口点云');meta=json.loads((data/'模型参数.json').read_text(encoding='utf-8'));inputs=[]
 for name in NAMES:
  entry=next(r for r in meta['models'] if r['name']==name);p=data/entry['file'];assert sha(p)==entry['output_sha256']
  inputs.append({'name':name,'path':str(p),'point_count':entry['point_count'],'reference_volume_m3':entry['reference_volume_m3'],
   'sha256':entry['output_sha256'],'closed_bounds_m':entry['closed_observed_bounds_m'],'closed_point_count':entry['closed_point_count'],
   'opening_count':entry['opening_count'],'source_closed_pcd':entry['source_pcd'],'source_closed_sha256':entry['source_pcd_sha256']})
 manifest={'closed_experiment':str(closed),'fixed_closed_frame_and_positions':True,'fixed_closed_voxel_grid':True,'timestamp':stamp,'root':str(root),'runtime':str(runtime),'inputs':inputs,'methods':METHODS,'segmentation':False,
 'timing':'One run; from in-memory input through fixed-frame transformation/normals/grid construction, area/reconstruction and volume; excludes input read, output write, external validation and GUI; frozen internal diagnostic costs remain included; fixed PCA loaded outside timer. Language, threading and implementation differ; descriptive times only.',
 'python':sys.version,'python_executable':sys.executable,'numpy':numpy.__version__,'scipy':scipy.__version__,'open3d':open3d.__version__,'platform':platform.platform(),
 'poisson_exe':str(exe),'poisson_exe_sha256':sha(exe),'poisson_source_sha256':sha(runtime/'poisson_batch.cpp'),'program_sha256':sha(original),
 'parameters':{'h_m':.02,'band_half_width_m':.005,'top_band_m':.01,'angular_bins':180,'guard':True,'gate':False,'voxel_fill_m':.02,'poisson_normal_radius_m':.02,'poisson_normal_threads':8,'poisson_normal_orientation':'centroid viewpoint then flip all','poisson_reconstruction':'PCL constructor defaults'}}
 save(root/'manifest.json',manifest);Path('open001_active.txt').write_text(str(root),encoding='utf-8');results=[]
 save(root/'progress.json',{'complete':False,'completed':0,'total':20})
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8'})
 for case,entry in enumerate(inputs):
  for method in METHODS:
   key=f'{case+1:02d}_{method}';print('START',key,entry['name'],flush=True);start=time.perf_counter()
   try:
    with (root/'logs'/(key+'.log')).open('w',encoding='utf-8') as log:
     proc=subprocess.run([sys.executable,'-u',str(root/'code'/Path(__file__).name),'worker',str(root),str(case),method],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2100)
    p=root/'results'/key/'result.json'
    row=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'model':entry['name'],'method':method,'status':'failed','error':'worker exit '+str(proc.returncode)}
   except Exception:row={'model':entry['name'],'method':method,'status':'failed','error':traceback.format_exc()}
   row['worker_wall_seconds']=time.perf_counter()-start;results.append(row);save(root/'results/all_results.json',results)
   save(root/'progress.json',{'complete':False,'completed':len(results),'total':20,'latest':row})
   print('DONE',key,row['status'],row.get('volume_m3'),row.get('core_seconds'),flush=True)
 assert all(sha(Path(r['path']))==r['sha256'] for r in inputs)
 fields=['model','method','status','points','reference_volume_m3','volume_m3','signed_relative_error_pct','absolute_relative_error_pct','core_seconds','read_seconds','worker_wall_seconds','input_sha256','error']
 csvwrite(root/'results/run_results.csv',[{k:r.get(k,'') for k in fields} for r in results])
 checks=[]
 for i in range(1,5):
  a=numpy.load(root/f'results/{i:02d}_Proposed_section/areas.npz');b=numpy.load(root/f'results/{i:02d}_PCA_2D_convex/areas.npz')
  assert numpy.array_equal(a['positions'],b['positions']) and numpy.array_equal(a['counts'],b['counts'])
  checks.append({'model':NAMES[i-1],'same_planes_and_band_counts':True,'fixed_closed_positions':bool(numpy.array_equal(a['positions'],numpy.load(closed/f'results/{i:02d}_Proposed_section/areas.npz')['positions']))})
 save(root/'report/validation_checks.json',{'inputs_unchanged':True,'slice_comparisons':checks,'all_twenty_records':len(results)==20,'failed':sum(r['status']=='failed' for r in results)})
 save(root/'progress.json',{'complete':True,'completed':20,'total':20,'failed':sum(r['status']=='failed' for r in results)})
 print('ALL_COMPLETE',root,flush=True)

if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],sys.argv[4])
 else:launch()
