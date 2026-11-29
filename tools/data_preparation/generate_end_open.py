"""Deterministic cap removal from existing closed 0.003 m surface PCDs."""
from pathlib import Path
import json, csv, hashlib, shutil
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCE=Path(r'E:\非分叉结构点云\点云0.003m')
OUT=Path(r'E:\非分叉结构点云\点云0.003m端部开口')
TOL=4e-7
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()

def read(p):
 with p.open('rb') as f:
  lines=[]
  while True:
   line=f.readline();assert line
   lines.append(line.decode('ascii').strip())
   if line.startswith(b'DATA '):break
  assert lines[-1]=='DATA binary' and 'FIELDS x y z rgb' in lines
  n=int(next(s.split()[1] for s in lines if s.startswith('POINTS ')))
  data=np.fromfile(f,dtype=DT)
 assert len(data)==n
 return data

def write(p,a):
 if p.exists():
  assert read(p).tobytes()==a.tobytes(),'Existing PCD differs; refusing overwrite'
  return
 header=f'# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(a)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n'
 with p.open('xb') as f:f.write(header.encode('ascii'));a.tofile(f)

def caps(m):
 p=m['parameters'];k=m['kind']
 if k=='bend':
  return [(s,np.array([np.cos(u),0,np.sin(u)]),np.array([-np.sin(u),0,np.cos(u)]),.22) for s,u in [('start',-np.pi/3),('end',np.pi/3)]]
 if k=='hyperboloid':return [(s,np.array([0,0,z]),np.array([0,0,1]),.35*np.sqrt(1+(z/.7)**2)) for s,z in [('lower',-.8),('upper',.8)]]
 if k=='cone':return [('base',np.zeros(3),np.array([0,0,1]),p['bottom_radius_m'])]
 return [('lower',np.zeros(3),np.array([0,0,1]),p.get('radius_m',p.get('bottom_radius_m'))),('upper',np.array([0,0,p['height_m']]),np.array([0,0,1]),p.get('radius_m',p.get('top_radius_m')))]

def main():
 meta=json.loads((SOURCE/'模型参数.json').read_text(encoding='utf-8'))
 selected=[m for m in meta['models'] if m['kind'] in ['cylinder','frustum','bend','cone','hyperboloid']]
 jobs=[]
 for m in selected:
  for mode in (['单端开口','双端开口'] if m['kind']!='cone' else ['底部开口']):
   jobs.append((m,mode,m['name'].replace('零壁厚封闭','零壁厚'+mode)))
 OUT.mkdir(parents=True,exist_ok=True)
 expected=[n+'.pcd' for _,_,n in jobs]+['模型参数.json','数据清单.csv','各模型体积.txt','验证记录.json','README.md','配色预览.png','generate_end_open.py']
 assert not any((OUT/n).exists() for n in expected if not n.endswith('.pcd')),'Output conflict; refusing overwrite'
 before={str(p):sha(p) for p in SOURCE.iterdir() if p.is_file()}
 records=[];previews=[]
 for m in selected:
  src=SOURCE/(m['name']+'.pcd');assert sha(src)==m['pcd_file']['sha256']
  a=read(src);xyz=np.column_stack([a[s] for s in ['x','y','z']]);q=xyz.astype(float)-m['original_translation_m']
  definitions=caps(m);masks=[]
  for label,center,normal,radius in definitions:
   delta=q-center;d=delta@normal;rad=np.linalg.norm(delta-d[:,None]*normal,axis=1)
   mask=(np.abs(d)<=TOL)&(rad<=radius+TOL)
   assert mask.sum()>100
   masks.append(mask)
  for _,mode,name in [j for j in jobs if j[0]['name']==m['name']]:
   count=len(masks) if mode=='双端开口' else 1
   removed=np.logical_or.reduce(masks[:count]);idx=np.flatnonzero(~removed);out=a[idx].copy()
   assert 0<len(out)<len(a)
   file=OUT/(name+'.pcd');write(file,out);back=read(file)
   assert back.tobytes()==out.tobytes()
   assert len(np.unique(back['rgb']))==1 and np.isfinite(xyz[idx]).all()
   assert len(np.unique(xyz[idx].view('V12').reshape(-1)))==len(idx)
   index_file=OUT/(name+'_点索引.npz')
   if index_file.exists():
    with np.load(index_file) as prior:
     assert np.array_equal(prior['kept_source_indices'],idx) and np.array_equal(prior['removed_source_indices'],np.flatnonzero(removed))
   else:np.savez_compressed(index_file,kept_source_indices=idx,removed_source_indices=np.flatnonzero(removed))
   # Independent Open3D read via ASCII temporary path for Windows compatibility.
   import tempfile
   with tempfile.TemporaryDirectory(prefix='capcheck_') as tmp:
    check=Path(tmp)/'cloud.pcd';shutil.copyfile(file,check);cloud=o3d.io.read_point_cloud(str(check))
    assert np.array_equal(np.asarray(cloud.points),xyz[idx].astype(float))
    rgb=np.column_stack([(out['rgb']>>16)&255,(out['rgb']>>8)&255,out['rgb']&255])
    assert np.array_equal(np.rint(np.asarray(cloud.colors)*255).astype(np.uint8),rgb)
   for i in range(count):assert not np.any(masks[i][idx])
   for i in range(count,len(masks)):assert np.count_nonzero(masks[i][idx])==np.count_nonzero(masks[i])
   rec={'name':name,'source_model':m['name'],'kind':m['kind'],'opening_mode':mode,'parameters':m['parameters'],'length_scale':1.,'voxel_width_m':.003,'units':'m','source_pcd':str(src),'source_sha256':sha(src),'source_point_count':len(a),'point_count':len(out),'removed_point_count':int(removed.sum()),'removed_point_fraction':float(removed.mean()),'reference_volume_m3':m['reference_volume_m3'],'analytic_volume_m3':m['analytic_volume_m3'],'reference_definition':'Volume of the original complete closed source mesh; target is recovery of original solid volume, not a volume uniquely defined by the open surface','cap_plane_tolerance_m':TOL,'cap_rim_policy':'Points satisfying the plane and disk tests are removed, including shared rim points within tolerance; a submicrometre boundary band can be affected','opening_geometry':[{'label':label,'center_world_m':(center+m['original_translation_m']).tolist(),'unit_normal':normal.tolist(),'radius_m':radius,'removed':i<count,'source_cap_points':int(masks[i].sum())} for i,(label,center,normal,radius) in enumerate(definitions)],'pcd_sha256':sha(file),'index_file':name+'_点索引.npz','validation':{'exact_source_subset':True,'binary_readback_exact':True,'open3d_xyz_rgb_exact':True,'finite':True,'duplicate_points':0,'solid_color':True,'removed_caps_absent':True,'other_caps_preserved':True}}
   records.append(rec);rng=np.random.default_rng(20261031);show=rng.choice(len(out),min(16000,len(out)),replace=False);previews.append((m['english']+' / '+('both caps' if count==2 else 'one cap'),xyz[idx][show],rgb[show]))
   print('COMPLETE',name,len(out),'removed',int(removed.sum()),flush=True)
 assert all(sha(Path(p))==h for p,h in before.items())
 fig=plt.figure(figsize=(14,13))
 for i,(label,points,rgb) in enumerate(previews,1):
  ax=fig.add_subplot(3,3,i,projection='3d');ax.scatter(*points.T,c=rgb/255,s=1,depthshade=False);ax.set_title(label,fontsize=10);ax.view_init(35,-62);ax.set_box_aspect(np.maximum(np.ptp(points,axis=0),.1));ax.tick_params(labelsize=6)
 fig.tight_layout();fig.savefig(OUT/'配色预览.png',dpi=160);plt.close(fig)
 report={'models':records,'source_files_unchanged':True,'source_sha256':before,'point_order':'Original PCD order preserved; source indices are zero-based','randomness':'No random deletion or resampling; random subset used only for preview','segmentation_or_estimator_run':False}
 (OUT/'模型参数.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'验证记录.json').write_text(json.dumps({'all_passed':True,'source_files_unchanged':True,'models':[{'name':r['name'],**r['validation']} for r in records]},ensure_ascii=False,indent=2),encoding='utf-8')
 cols=['name','source_model','opening_mode','source_point_count','point_count','removed_point_count','removed_point_fraction','reference_volume_m3','analytic_volume_m3','pcd_sha256']
 with (OUT/'数据清单.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,cols);w.writeheader();w.writerows([{k:r[k] for k in cols} for r in records])
 (OUT/'各模型体积.txt').write_text('\n'.join(f"{r['name']}\t{r['reference_volume_m3']:.5f} m³" for r in records)+'\n',encoding='utf-8')
 (OUT/'README.md').write_text('''# 原尺寸0.003 m端部开口点云

共9个二进制XYZ RGB PCD：圆柱、圆台、弯管、单叶双曲面的单端与双端开口，以及圆锥底部开口。单端固定删除lower/start，保留upper/end；圆锥不删除尖顶。每个点云保持源数据纯色。

仅按模型的已知平面与圆盘范围删除封口点，不重新采样、放大或补点。平面容差4e-7 m，符合条件的共享边缘点也删除；可能影响极薄边缘带。未删除点的XYZ/RGB与源PCD逐位一致，顺序不变。每个NPZ包含从0开始的保留/删除源点索引。0.003 m仍为源点云名义体素宽度，不保证等距。

参考体积为删除前完整封闭源网格的体积，用于评估从开口表面恢复原实体体积；不是开口表面自身唯一确定的体积。精度计算请使用模型参数.json中的双精度reference_volume_m3，TXT仅显示5位小数。

JSON记录开口平面、半径、删除比例、源和输出哈希。原闭合点云与模型未修改；未运行分割或体积估计算法。球、椭球和正方体不属于本轮圆盘端盖删除实验，未人为切除其侧面。
''',encoding='utf-8')
 shutil.copyfile(__file__,OUT/'generate_end_open.py')
 print('ALL_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
