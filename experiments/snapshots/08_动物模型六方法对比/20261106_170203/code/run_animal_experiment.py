from pathlib import Path
from datetime import datetime
import os,sys,json,re,time,shutil,subprocess,traceback,hashlib
import numpy as np
from scipy.spatial import cKDTree
from run_branch_full_experiment import read_raw,sha,save
from convert_obj_pcd import read_obj,stats

BASE=Path(r'E:\多分支点云\Blender模型转成的pcd彩色点云及对应的体积文件（0.005m）')
MESH=BASE/'原有模型'
NAMES=['白鹅_零壁厚封闭','金羽公鸡_零壁厚封闭','黑白花牛_零壁厚封闭','灰象_零壁厚封闭','棕鹿_零壁厚封闭','赤褐章鱼_零壁厚封闭']
ENGLISH=['Goose','Rooster','Cow','Elephant','Deer','Octopus']
METHODS=['Full_pipeline','No_decomposition','PCA_2D_convex','Voxel_fill','Poisson_PCL','Convex_3D']
def sampled_surface_distances(points,vertices,faces):
 tri=vertices[faces];tree=cKDTree(tri.mean(1));_,ix=tree.query(points,k=24,workers=8)
 t=tri[ix];q=points[:,None,:];a=t[:,:,0];u=t[:,:,1]-a;v=t[:,:,2]-a;r=q-a
 d00=(u*u).sum(2);d01=(u*v).sum(2);d11=(v*v).sum(2);d20=(r*u).sum(2);d21=(r*v).sum(2);den=d00*d11-d01*d01
 ok=den>1e-24;safe=np.where(ok,den,1);s=(d11*d20-d01*d21)/safe;z=(d00*d21-d01*d20)/safe
 normal=np.cross(u,v);norm=np.linalg.norm(normal,axis=2)
 distance=np.where(ok&(s>=-1e-9)&(z>=-1e-9)&(s+z<=1+1e-9),np.abs((r*normal).sum(2))/np.maximum(norm,1e-30),np.inf)
 for j in range(3):
  aa=t[:,:,j];vv=t[:,:,(j+1)%3]-aa;rr=q-aa
  t0=np.clip((rr*vv).sum(2)/np.maximum((vv*vv).sum(2),1e-30),0,1)
  distance=np.minimum(distance,np.linalg.norm(rr-t0[:,:,None]*vv,axis=2))
 return distance.min(1)
def inventory(root):
 truth={}
 for line in (BASE/'各模型体积.txt').read_text(encoding='utf-8-sig').splitlines():
  m=re.match(r'^(.*?)\s+([\d.]+)\s*m',line)
  if m:truth[m[1]]=float(m[2])
 inputs=[]
 for i,(name,english) in enumerate(zip(NAMES,ENGLISH)):
  print('AUDIT',name,flush=True);pcd=BASE/(name+'.pcd');mesh=MESH/(name+'.obj')
  if not mesh.exists():mesh=Path(r'E:\多分支点云\Blender生成的模型')/(name+'.obj')
  raw=read_raw(pcd);points=np.column_stack([raw[k] for k in 'xyz']);assert np.isfinite(points).all()
  v,colors,f=read_obj(str(mesh));area,volume=stats(v,f)
  assert abs(volume-truth[name])<=.0000051
  edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);sorted_edges=np.sort(edges,axis=1)
  _,inv,counts=np.unique(sorted_edges,axis=0,return_inverse=True,return_counts=True)
  direction=np.where(edges[:,0]<edges[:,1],1,-1);balance=np.bincount(inv,weights=direction)
  assert np.all(counts==2) and np.all(balance==0)
  del edges,sorted_edges,inv,counts,balance,direction
  rng=np.random.default_rng(2026110600+i);sample=points[rng.choice(len(points),min(5000,len(points)),replace=False)].astype(float)
  nn=cKDTree(points).query(sample,k=2,workers=8)[0][:,1];assert np.all(nn>0)
  dist=sampled_surface_distances(sample[:1000],v,f)
  assert dist.max()<1e-5
  bbox=np.array([points.min(0),points.max(0)])
  other=Path(r'E:\多分支点云\Blender模型转成的pcd彩色点云及对应的体积文件（0.003m）')/pcd.name
  e={'name':name,'english':english,'family':english,'variant':'闭合','path':str(pcd),'pcd_file':str(pcd),'sha256':sha(pcd),'pcd_sha256':sha(pcd),'point_count':len(raw),'reference_volume_m3':volume,'reference_basis':'Unrounded signed-volume magnitude of the supplied closed source OBJ; agrees with supplied five-decimal volume table.','supplied_volume_m3_5dp':truth[name],'source_obj':str(mesh),'source_obj_sha256':sha(mesh),'mesh_vertices':len(v),'mesh_triangles':len(f),'mesh_closed_consistently_oriented':True,'bounds_m':bbox.tolist(),'closed_bounds_m':bbox.tolist(),'nearest_neighbor_quantiles_m':{str(q):float(np.quantile(nn,q)) for q in [.01,.05,.5,.95,.99]},'nearest_neighbor_query_count':len(sample),'max_sampled_point_to_mesh_distance_m':float(dist.max()),'surface_validation_queries':min(1000,len(sample)),'identical_to_003_named_file':other.exists() and sha(other)==sha(pcd),'other_003_path':str(other) if other.exists() else None,'sampling_note':'Directory is labeled 0.005m; no uniform actual sampling interval inferred solely from name. Supplied coordinates unchanged.'}
  inputs.append(e);save(root/'report/input_inventory.json',inputs)
  del raw,points,v,colors,f
 return inputs
def main():
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S');root=Path(r'E:\论文实验\08_动物模型六方法对比')/stamp
 for d in ['code','results','logs','report','plot_data']:(root/d).mkdir(parents=True)
 Path('animal_active.txt').write_text(str(root),encoding='utf-8')
 shutil.copy2(__file__,root/'code'/Path(__file__).name)
 inputs=inventory(root)
 frozen=Path(r'G:\deepseek做多分支点云体积计算\program_v5_closure.py')
 assert sha(frozen)=='eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470'
 shutil.copy2(frozen,root/'code/program_v5_closure.py');shutil.copy2('run_branch_full_experiment.py',root/'code/run_branch_full_experiment.py')
 shutil.copy2('convert_obj_pcd.py',root/'code/convert_obj_pcd.py')
 baseline=Path(Path('branch_compare_active.txt').read_text(encoding='utf-8').strip())
 shutil.copy2(baseline/'code/comparison_worker.py',root/'code/comparison_worker.py')
 runtime=Path(r'E:\paper_experiment_runtime')/('animals_'+stamp);runtime.mkdir()
 for name in ['poisson_batch.exe','poisson_batch.cpp']:
  shutil.copy2(baseline/'code'/name,root/'code'/name);shutil.copy2(baseline/'code'/name,runtime/name)
 for i,e in enumerate(inputs):e['output']=str(root/'results'/f'{i+1:02d}_Full_pipeline')
 save(root/'manifest.json',{'inputs':inputs,'methods':METHODS,'program_sha256':sha(frozen),'poisson_exe':str(runtime/'poisson_batch.exe'),'poisson_exe_sha256':sha(runtime/'poisson_batch.exe'),'runtime':str(runtime),'parameters':{'working_voxel':.025,'detail_voxel':.0125,'core_factor':.62,'step_m':.02,'band_m':.005,'top_band_m':.01,'angular_bins':180,'guard':True,'closure_gate':False,'voxel_fill_m':.02,'poisson_depth':8,'normal_radius_m':.02,'normal_threads':8,'normal_orientation':'centroid viewpoint then flip all'},'protocol':'Six predetermined closed animal-shaped synthetic objects; all six configurations freshly evaluated. No resampling, input changes, model-specific tuning, mesh repair, or shared Volume access. Full pipeline exports colored regions; ablation uses same calculate_part on whole input. Global sectional baselines independently estimate matching PCA/planes. Core timers exclude I/O/export/visualization; single execution, different languages/threading.'})
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','MPLBACKEND':'Agg'})
 rows=[]
 for i,e in enumerate(inputs):
  for method in METHODS:
   key=f'{i+1:02d}_{method}';out=root/'results'/key;print('START',key,e['name'],flush=True)
   try:
    if method=='Full_pipeline':
     (out/'部件点云').mkdir(parents=True);(out/'部件分析').mkdir()
     command=[sys.executable,'-u',str(root/'code/run_branch_full_experiment.py'),'worker',str(root),str(i)]
    else:command=[sys.executable,'-u',str(root/'code/comparison_worker.py'),str(root),str(i),method]
    with (root/'logs'/f'{key}.log').open('w',encoding='utf-8') as log:p=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    if method=='Full_pipeline':
     r=json.loads((out/'计算记录.json').read_text(encoding='utf-8'))
     row={'model':e['name'],'method':method,'status':'computed_with_segmentation_diagnostics' if r['complete'] else 'failed','points':e['point_count'],'reference_volume_m3':e['reference_volume_m3'],'volume_m3':r.get('volume_m3'),'absolute_relative_error_pct':r.get('absolute_relative_error_pct'),'signed_relative_error_pct':r.get('signed_relative_error_pct'),'core_seconds':r.get('core_seconds'),'parts':r.get('parts'),'input_sha256':e['sha256'],'error':r.get('error')}
    else:row=json.loads((out/'result.json').read_text(encoding='utf-8'))
   except Exception:row={'model':e['name'],'method':method,'status':'failed','error':traceback.format_exc()}
   row.update({'case_index':i,'english':e['english'],'result_directory':str(out)})
   rows.append(row);save(root/'results/all_results.json',rows);save(root/'progress.json',{'complete':False,'records':len(rows),'total':36,'latest':row})
   print('DONE',len(rows),row['status'],row.get('absolute_relative_error_pct'),flush=True)
 assert all(sha(e['pcd_file'])==e['sha256'] for e in inputs)
 save(root/'progress.json',{'complete':True,'records':36,'failed':sum(r['status']=='failed' for r in rows),'poisson_warnings':sum(r['status']=='diagnostic_warning' for r in rows)})
 print('ALL_COMPLETE',root,flush=True)
if __name__=='__main__':main()
