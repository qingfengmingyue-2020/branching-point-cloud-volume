from pathlib import Path
import json,csv,os,subprocess,shutil,hashlib
out=Path('E:/体积测量实测数据/2广场雕塑/三种方法对比/20261123_170556');runtime=Path('E:/paper_experiment_runtime/sculptures_20261123_170556')
exe=runtime/'x64/Release/poisson_batch.exe';shutil.copy2(exe,out/'poisson_normal_fallback.exe');shutil.copy2(runtime/'poisson_batch.cpp',out/'poisson_normal_fallback.cpp')
rows=json.loads((out/'results.json').read_text(encoding='utf-8'))
manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'));manifest['normal_fallback']='Only points with nonfinite radius-0.02m normals are re-estimated with K=20; all input points retained.';manifest['fallback_exe_sha256']=hashlib.sha256(exe.read_bytes()).hexdigest();(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
env=os.environ.copy();env['PATH']='D:/PCL/PCL 1.12.1/bin;D:/PCL/PCL 1.12.1/3rdParty/VTK/bin;'+env.get('PATH','')
for r in rows:
 i=r['model'];case=out/f'Sculpture_{i}';print('START',i,flush=True)
 with (case/'poisson_normal_fallback.log').open('w',encoding='utf-8') as f:p=subprocess.run([str(exe),str(runtime/f'sculpture_{i}.pcd'),str(runtime/f'sculpture_{i}.ply')],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
 log=(case/'poisson_normal_fallback.log').read_text(encoding='utf-8',errors='replace')
 if p.returncode:raise RuntimeError(log[-3000:])
 d=json.loads(next(l.split('RESULT_JSON ',1)[1] for l in log.splitlines() if l.startswith('RESULT_JSON ')));d['normal_repaired_count']=int(next(l.split()[-1] for l in log.splitlines() if l.startswith('NORMAL_REPAIR_COUNT ')));d['normal_fallback_k']=20
 (case/'poisson_details.json').write_text(json.dumps(d,indent=2),encoding='utf-8');shutil.copy2(runtime/f'sculpture_{i}.ply',case/'poisson_reconstructed.ply')
 r.pop('poisson_error',None);r['poisson_m3']=d['volume_m3'];r['poisson_status']='mesh_edge_warning' if any(d[k] for k in ['boundary_edges','nonmanifold_edges','inconsistent_edges']) else 'passed_edge_checks';r.update({k:d[k] for k in ['boundary_edges','nonmanifold_edges','inconsistent_edges','degenerate_triangles','normal_repaired_count']});r['poisson_difference_from_fit_pct']=abs(r['poisson_m3']-r['geometric_fit_m3'])/r['geometric_fit_m3']*100
 (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');print('DONE',i,json.dumps(d),flush=True)
fields=list(dict.fromkeys(k for r in rows for k in r))
with (out/'三种方法体积对比.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
v=json.loads((out/'validation.json').read_text());v.update({'poisson_failures':0,'normal_fallback_k':20,'all_points_retained_for_poisson':True,'normal_repaired_counts':[r['normal_repaired_count'] for r in rows]});(out/'validation.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
print('ALL_COMPLETE',flush=True)
