from pathlib import Path
import sys,os,json,csv,shutil,time,math,hashlib,subprocess,traceback,importlib.util
from datetime import datetime
import numpy as np

FOLDERS=[Path(r'E:\论文实验\分支闭合点云'),Path(r'E:\论文实验\分支开口点云')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)),encoding='utf-8')
def csvwrite(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def import_file(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def write_pcd(path,raw):
 n=len(raw)
 header=f'VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n'
 with Path(path).open('xb') as f:f.write(header.encode('ascii'));raw.tofile(f)
def read_raw(p):
 with Path(p).open('rb') as f:
  while True:
   line=f.readline();assert line
   if line.startswith(b'DATA '):assert line.strip()==b'DATA binary';break
  offset=f.tell()
 dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
 return np.memmap(p,dtype=dtype,mode='r',offset=offset)
def worker(batch,index):
 batch=Path(batch);manifest=json.loads((batch/'manifest.json').read_text(encoding='utf-8'));e=manifest['inputs'][int(index)];out=Path(e['output'])
 P=import_file(batch/'code/program_v5_closure.py','frozen_branch')
 P.ENABLE_SURFACE_CLOSURE_GATE=False;P.OPEN_VIEWER=False;P.GUARD_OPEN_COMPONENTS=True;P.ALLOW_COMPONENT_BAND_EXPANSION=False
 result={'case':e['name'],'input':e['pcd_file'],'input_sha256':e['pcd_sha256'],'complete':False,'reference_volume_m3':e['reference_volume_m3']}
 try:
  P.validate_parameters();P.validate_segmentation_parameters()
  raw=read_raw(e['pcd_file']);points=np.column_stack([raw[k] for k in 'xyz']).astype(np.float64)
  assert len(points)==e['point_count'] and sha(e['pcd_file'])==e['pcd_sha256'] and np.isfinite(points).all()
  started=time.perf_counter();labels,events,segmentation=P.segment_in_memory(points);segtime=time.perf_counter()-started
  save(out/'分割诊断.json',segmentation);save(out/'切割记录.json',events)
  palette=['#7F8FA6','#409BDD','#EE795C','#35AD7A','#8D70CF','#E5B63F','#31B6B1','#D969A2','#697CC5','#A1B94D','#B66F45','#48A7BA','#AB77AA','#C29C53','#547E76','#C56772']
  colored=np.array(raw);entries=list(P.region_entries(labels,events,Path(e['pcd_file']),e['pcd_sha256']));mapping=[]
  for j,(entry,ids) in enumerate(entries):
   if j<len(palette):color=palette[j]
   else:
    import colorsys
    rgb=colorsys.hsv_to_rgb((j*.61803398875)%1,.60,.83);color='#'+''.join(f'{round(v*255):02X}' for v in rgb)
   code=int(color[1:],16);colored['rgb'][ids]=code
   name=entry['region_name']+'.pcd';part=np.array(raw[ids]);part['rgb']=code
   write_pcd(out/'部件点云'/name,part)
   back=read_raw(out/'部件点云'/name);assert np.array_equal(back.view('V16'),part.view('V16'));del back
   mapping.append({'number':entry['number'],'label':entry['label'],'parent_label':entry['parent_label'],'name':entry['region_name'],'point_count':len(ids),'color_hex':color,'part_pcd':name})
  write_pcd(out/'彩色分割总览.pcd',colored)
  overview=read_raw(out/'彩色分割总览.pcd');assert all(np.array_equal(overview[k],raw[k]) for k in 'xyz');del overview
  np.savez_compressed(out/'分割标签与原始点索引.npz',labels=labels,original_indices=np.arange(len(points),dtype=np.int64))
  csvwrite(out/'标签颜色对应表.csv',mapping);save(out/'标签颜色对应表.json',mapping)
  assert sum(len(ids) for _,ids in entries)==len(points)
  rows=[];coretime=segtime
  for entry,ids in entries:
   print('PART',entry['region_name'],len(ids),flush=True)
   if len(ids)<6:raise ValueError('Part has fewer than six points')
   t=time.perf_counter();r=P.calculate_part(points[ids]);duration=time.perf_counter()-t;coretime+=duration
   r['source_indices']=[ids[ix] for ix in r['source_indices']]
   P.save_part(out/'部件分析'/entry['region_name'],entry,points[ids],r)
   rows.append({'number':entry['number'],'label':entry['label'],'region':entry['region_name'],'point_count':len(ids),'volume_m3':r['volume_m3'],'slice_count':len(r['layers']),'core_seconds':duration,'warnings':r['warnings']})
   save(out/'部件体积_进行中.json',rows)
  volume=math.fsum(r['volume_m3'] for r in rows);error=100*(volume/e['reference_volume_m3']-1)
  assert sha(e['pcd_file'])==e['pcd_sha256']
  result.update({'complete':True,'status':'completed_with_diagnostics','point_count':len(points),'parts':len(rows),'volume_m3':volume,'volume_display_m3':f'{volume:.5f}','signed_relative_error_pct':error,'absolute_relative_error_pct':abs(error),'segmentation_seconds':segtime,'core_seconds':coretime,'parts_point_sum':sum(r['point_count'] for r in rows),'records':rows,'segmentation':segmentation,'gate_enabled':False,'elapsed_including_output_seconds':time.perf_counter()-started})
  csvwrite(out/'部件体积.csv',rows)
  (out/'体积汇总.txt').write_text(f"完整汇总（精度尚需根据参考值评估）\n总体积：{volume:.5f} m3\n参考体积：{e['reference_volume_m3']:.5f} m3\n相对误差：{abs(error):.5f}%\n部件数：{len(rows)}\n所有部件未舍入值求和。详细诊断见JSON。\n",encoding='utf-8')
 except Exception:
  result.update({'status':'failed','error':traceback.format_exc()});print(result['error'],flush=True)
 save(out/'计算记录.json',result);print('RESULT',result['complete'],result.get('volume_m3'),flush=True)
def launch():
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S');batch=Path(r'E:\论文实验\05_规则多分支完整流程')/stamp
 (batch/'code').mkdir(parents=True);(batch/'logs').mkdir();(batch/'report').mkdir()
 source=Path(r'G:\deepseek做多分支点云体积计算\program_v5_closure.py')
 assert sha(source)=='eb3ab4bdf675cd5874fe04381477be4ff9eb60810bbfc7eea1d3dfb76e09e470'
 shutil.copy2(source,batch/'code/program_v5_closure.py');shutil.copy2(__file__,batch/'code'/Path(__file__).name)
 inputs=[]
 for folder in FOLDERS:
  m=json.loads((folder/'模型参数.json').read_text(encoding='utf-8'))
  for r in m['models']:
   assert sha(r['pcd_file'])==r['pcd_sha256']
   out=folder/'分割切片体积结果'/r['name']/stamp
   (out/'部件点云').mkdir(parents=True);(out/'部件分析').mkdir()
   inputs.append({**r,'output':str(out)})
 save(batch/'manifest.json',{'inputs':inputs,'program_sha256':sha(source),'segmentation_enabled':True,'surface_gate_enabled':False,'guard_enabled':True,'parameters_tuned':False,'shared_Volume_directory_used':False,'timer':'segmentation + all calculate_part calls; excludes export and plots','color_policy':'Deterministic pure colors by ordered label within each result. Labels are not anatomically matched across closed/open inputs.'})
 Path('branch_full_active.txt').write_text(str(batch),encoding='utf-8');results=[]
 env=os.environ.copy();env.update({'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','MPLBACKEND':'Agg'})
 for i,e in enumerate(inputs):
  print('START',i,e['name'],flush=True)
  try:
   with (batch/'logs'/f'{i+1:02d}.log').open('w',encoding='utf-8') as f:
    proc=subprocess.run([sys.executable,'-u',str(batch/'code'/Path(__file__).name),'worker',str(batch),str(i)],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
   rp=Path(e['output'])/'计算记录.json';r=json.loads(rp.read_text(encoding='utf-8'))
  except Exception:r={'case':e['name'],'complete':False,'status':'failed','error':traceback.format_exc()};save(Path(e['output'])/'计算记录.json',r)
  results.append(r);save(batch/'results.json',results);save(batch/'progress.json',{'complete':False,'completed':len(results),'total':8,'latest':{'case':r['case'],'complete':r['complete'],'parts':r.get('parts'),'error_pct':r.get('absolute_relative_error_pct')}})
  print('DONE',r['case'],r['complete'],r.get('parts'),r.get('absolute_relative_error_pct'),flush=True)
 save(batch/'progress.json',{'complete':True,'completed':8,'failed':sum(not r['complete'] for r in results)})
 print('ALL_COMPLETE',batch,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3])
 else:launch()
