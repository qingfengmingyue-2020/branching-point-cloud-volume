from pathlib import Path
import json,csv,hashlib,shutil,tempfile,math,sys
import numpy as np
from scipy.spatial import cKDTree

SOURCE=Path(r'E:\论文实验\非分支闭合点云')
OUT=Path(r'E:\论文实验\非分支开口点云')
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
TOL=4e-7
NAMES=['圆柱','圆锥','弯管','单叶双曲面体']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with Path(p).open('rb') as f:
  fields={}
  while True:
   line=f.readline();assert line
   s=line.decode('ascii').split()
   if s:fields[s[0]]=s[1:]
   if s and s[0]=='DATA':break
  offset=f.tell()
 assert fields['FIELDS']==['x','y','z','rgb'] and fields['DATA']==['binary']
 n=int(fields['POINTS'][0]);assert Path(p).stat().st_size==offset+n*16
 return np.memmap(p,dtype=DT,mode='r',offset=offset,shape=(n,))
def obj(p):
 v=[];f=[]
 for line in Path(p).read_text(encoding='utf-8').splitlines():
  s=line.split()
  if s and s[0]=='v':v.append(list(map(float,s[1:4])))
  if s and s[0]=='f':
   ids=[int(x.split('/')[0])-1 for x in s[1:]]
   for j in range(1,len(ids)-1):f.append([ids[0],ids[j],ids[j+1]])
 return np.asarray(v),np.asarray(f,dtype=np.int32)
def cap_planes(name,r):
 p=r['geometry_parameters'];shift=np.asarray(r['translation_m'])
 if name=='弯管':
  result=[]
  for label,u in [('start',-math.pi/3),('end',math.pi/3)]:
   result.append((label,np.array([math.cos(u),0,math.sin(u)])+shift,np.array([-math.sin(u),0,math.cos(u)]),p['cross_section_radius_m']))
  return result
 if name=='单叶双曲面体':
  a=p['a_m'];c=p['c_m']
  return [(label,np.array([0.,0.,z])+shift,np.array([0.,0.,1.]),a*math.sqrt(1+(z/c)**2)) for label,z in [('lower',p['local_z_min_m']),('upper',p['local_z_max_m'])]]
 radius=p.get('radius_m',p.get('bottom_radius_m'))
 if name=='圆锥':return [('base',shift,np.array([0.,0.,1.]),radius)]
 return [(label,np.array([0.,0.,z])+shift,np.array([0.,0.,1.]),radius) for label,z in [('lower',0.),('upper',p['height_m'])]]

def rim_mask(points,v,edges):
 # Actual polygonal rim, not an ideal circle: protect existing edge observations.
 a=v[edges[:,0]];b=v[edges[:,1]];mid=(a+b)/2
 _,near=cKDTree(mid).query(points,k=min(4,len(mid)),workers=4)
 if near.ndim==1:near=near[:,None]
 best=np.full(len(points),np.inf)
 for j in range(near.shape[1]):
  aa=a[near[:,j]];bb=b[near[:,j]];d=bb-aa
  t=np.clip(np.einsum('ij,ij->i',points-aa,d)/np.einsum('ij,ij->i',d,d),0,1)
  best=np.minimum(best,np.linalg.norm(points-aa-t[:,None]*d,axis=1))
 return best<=TOL

def main():
 metadata=json.loads((SOURCE/'生成记录.json').read_text(encoding='utf-8'))
 selected=[next(r for r in metadata['models'] if r['name']==name and r['voxel_m']==.001) for name in NAMES]
 files=[f"{r['name']}0.001_{'底面开口' if r['name']=='圆锥' else '双端开口'}.pcd" for r in selected]
 OUT.mkdir(parents=True,exist_ok=True)
 checkfiles=['模型参数.json','点云清单.csv','验证记录.json','参考体积.txt','说明.txt']
 if '--resume' not in sys.argv:checkfiles=files+checkfiles
 conflicts=[str(OUT/f) for f in checkfiles if (OUT/f).exists()]
 if conflicts:raise FileExistsError(conflicts)
 aux=OUT/'来源索引';aux.mkdir(exist_ok=True)
 records=[]
 for r,filename in zip(selected,files):
  name=r['name'];print('START',name,flush=True)
  src=SOURCE/r['file'];assert sha(src)==r['sha256']
  assert sha(r['source_obj'])==r['source_sha256']
  data=read(src);assert len(data)==r['point_count']
  face_path=Path(r['source_face_indices']);face_sha=sha(face_path);face_ids=np.load(face_path,mmap_mode='r');assert len(face_ids)==len(data)
  v,f=obj(r['source_obj']);tri=v[f]
  cap_flags=np.zeros(len(f),bool);percap=[];all_edges=[]
  for label,center,normal,radius in cap_planes(name,r):
   plane=np.abs((tri-center)@normal).max(axis=1)<=TOL
   assert plane.sum()>0
   cap_flags|=plane
   cf=f[plane];edges=np.sort(np.concatenate([cf[:,[0,1]],cf[:,[1,2]],cf[:,[2,0]]]),axis=1)
   unique,counts=np.unique(edges,axis=0,return_counts=True);rim=unique[counts==1]
   assert len(rim)>0 and np.all(np.bincount(rim.ravel())[np.unique(rim)]==2)
   all_edges.append(rim)
   percap.append({'label':label,'center_world_m':center.tolist(),'unit_normal':normal.tolist(),'radius_m':radius,'source_cap_face_count':int(plane.sum()),'boundary_edge_count':len(rim)})
  rim_edges=np.concatenate(all_edges)
  cap_vertices=np.zeros(len(v),bool);cap_vertices[np.unique(f[cap_flags])]=True
  side_vertices=np.zeros(len(v),bool);side_vertices[np.unique(f[~cap_flags])]=True
  cap_only=cap_vertices&~side_vertices
  removed=np.zeros(len(data),bool);valid=face_ids>=0
  removed[valid]=cap_flags[face_ids[valid]]
  # Vertex-origin candidates can be interior cap centers; do not retain those.
  vertex_points=np.flatnonzero(~valid)
  if len(vertex_points):
   xyz=np.column_stack([data[k][vertex_points] for k in 'xyz'])
   distances,nearest=cKDTree(v.astype(np.float32)).query(xyz,workers=4)
   assert np.max(distances)==0
   removed[vertex_points]=cap_only[nearest]
  protected=0
  for begin in range(0,len(data),250000):
   ids=np.flatnonzero(removed[begin:begin+250000])+begin
   if not len(ids):continue
   pts=np.column_stack([data[k][ids] for k in 'xyz']).astype(float)
   isrim=rim_mask(pts,v,rim_edges);removed[ids[isrim]]=False;protected+=int(isrim.sum())
  kept=np.flatnonzero(~removed);deleted=np.flatnonzero(removed)
  assert len(kept)>0 and len(deleted)>100
  assert not np.any(removed[valid]&~cap_flags[face_ids[valid]])
  n=len(kept);dest=OUT/filename
  header=f'# PCD v0.7; metres; source scale 1; nominal voxel 0.001; end caps removed\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n'
  if not dest.exists():
   with dest.open('xb') as file:
    file.write(header.encode('ascii'))
    for begin in range(0,n,250000):data[kept[begin:begin+250000]].tofile(file)
  back=read(dest);bounds=[]
  for begin in range(0,n,250000):
   ids=kept[begin:begin+250000]
   assert np.array_equal(back[begin:begin+len(ids)].view('V16'),data[ids].view('V16'))
  points=np.column_stack([back[k] for k in 'xyz']);assert np.isfinite(points).all()
  assert len(np.unique(points.view('V12').ravel()))==n
  bounds=np.array([points.min(0),points.max(0)]);original_bounds=np.asarray(r['bounds_m'])
  bounds_delta=bounds-original_bounds
  assert np.max(np.abs(bounds_delta))<.001
  assert len(np.unique(back['rgb']))==1 and int(back['rgb'][0])==int(r['color_hex'][1:],16)
  # Any retained cap-origin points must be on the actual cap rim.
  retained_cap=np.flatnonzero(valid&~removed)
  retained_cap=retained_cap[cap_flags[face_ids[retained_cap]]]
  if len(retained_cap):
   xyz=np.column_stack([data[k][retained_cap] for k in 'xyz']).astype(float)
   assert rim_mask(xyz,v,rim_edges).all()
  import open3d as o3d
  with tempfile.TemporaryDirectory(prefix='open001_verify_') as temp:
   temp_path=Path(temp)/'cloud.pcd';shutil.copy2(dest,temp_path)
   cloud=o3d.io.read_point_cloud(str(temp_path))
   assert np.array_equal(np.asarray(cloud.points),points.astype(float))
   expected_rgb=np.array([int(r['color_hex'][i:i+2],16) for i in (1,3,5)])
   assert np.all(np.rint(np.asarray(cloud.colors)*255).astype(np.uint8)==expected_rgb)
   del cloud
  indices=aux/(Path(filename).stem+'_原始点索引.npz')
  np.savez_compressed(indices,kept_source_indices=kept,removed_source_indices=deleted,protected_cap_rim_source_indices=retained_cap)
  assert sha(src)==r['sha256'] and sha(r['source_obj'])==r['source_sha256'] and sha(face_path)==face_sha
  rec={'name':name,'file':filename,'opening_mode':'base_cap_removed' if name=='圆锥' else 'both_end_caps_removed','opening_count':len(percap),
   'nominal_voxel_width_m':.001,'scale':1,'units':'m','color_hex':r['color_hex'],'point_count':n,'closed_point_count':len(data),
   'removed_points':len(deleted),'removed_fraction':len(deleted)/len(data),'protected_cap_origin_rim_points':protected,
   'source_pcd':str(src),'source_pcd_sha256':r['sha256'],'source_obj':r['source_obj'],'source_obj_sha256':r['source_sha256'],
   'source_face_indices':str(face_path),'source_face_indices_sha256':face_sha,'opening_geometry':percap,
   'geometry_parameters':r['geometry_parameters'],'translation_m':r['translation_m'],'bounds_m':bounds.tolist(),
   'closed_observed_bounds_m':original_bounds.tolist(),'observed_bounds_change_m':bounds_delta.tolist(),
   'bounds_note':'Deleting finite cap samples can slightly change sampled extrema without shortening sidewalls or moving points. Measured difference must remain below the nominal voxel width.',
   'reference_volume_m3':r['reference_volume_m3'],'analytic_volume_m3':r['analytic_volume_m3'],
   'reference_definition':'Complete original closed solid, not the open surface itself.',
   'rim_tolerance_m':TOL,'rim_policy':'Keep existing source rim vertices and cap-origin samples within tolerance of polygonal rim edges; no sidewall points removed and no points added.',
   'point_indices_file':str(indices),'output_sha256':sha(dest),
   'validation':{'exact_xyz_rgb_source_subset':True,'original_point_order_preserved':True,'sidewall_source_points_preserved':True,'cap_interior_absent':True,
    'source_geometry_scale_unchanged':True,'observed_bounds_change_below_nominal_voxel':True,'finite':True,'duplicates':0,'single_color':True,'open3d_readback_exact':True,'source_files_unchanged':True}}
  records.append(rec);del points,back,data,face_ids,tri
  print('DONE',filename,n,'removed',len(deleted),flush=True)
 metadata={'complete':True,'models':records,'source_density':.001,'new_sampling':False,'points_added':False,'random_deletion':False,
 'segmentation_run':False,'volume_estimator_run':False}
 (OUT/'模型参数.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'验证记录.json').write_text(json.dumps({'all_passed':True,'models':[{'name':r['name'],**r['validation']} for r in records]},ensure_ascii=False,indent=2),encoding='utf-8')
 fields=['name','file','opening_mode','opening_count','closed_point_count','point_count','removed_points','removed_fraction','reference_volume_m3','color_hex','output_sha256']
 with (OUT/'点云清单.csv').open('x',encoding='utf-8-sig',newline='') as file:
  writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in records)
 (OUT/'参考体积.txt').write_text('\n'.join(f"{r['file']}\t{r['reference_volume_m3']:.10f} m3" for r in records)+'\n',encoding='utf-8')
 (OUT/'说明.txt').write_text('四类0.001 m端部开口点云\n圆柱、弯管、单叶双曲面体双端开口，圆锥删除底面、保留尖顶。\n从对应闭合PCD直接删除端盖来源点，不重新采样，不放大，不移动剩余点，不添加内壁。\n保留侧壁及已有端口圆周边缘点，端盖内侧顶点移除；边缘容差4e-7 m。容差范围内允许保留极薄的边缘带，不保留端盖面内部。\n颜色与闭合版本完全相同；所有保留点XYZ/RGB逐位一致且顺序不变。\n参考体积继续采用完整闭合源网格体积，JSON保存双精度。0.001 m为原闭合数据的名义体素宽度，不保证严格等距。\n来源索引文件夹保存保留/删除的闭合点云0起始索引及生成脚本，方便成对测试。\n本次没有运行分割或体积计算。\n',encoding='utf-8')
 shutil.copy2(__file__,aux/Path(__file__).name)
 print('ALL_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
