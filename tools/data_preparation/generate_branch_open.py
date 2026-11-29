"""Paired open surface datasets; original enclosed volume remains target only."""
from pathlib import Path
import json,csv,hashlib,shutil,gc
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra,connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from generate_end_open import read,write,sha

SRC=Path(r'E:\多分支点云\Blender模型转成的pcd彩色点云及对应的体积文件（0.005m）')
OUT=Path(r'E:\多分支点云_开口')
NAMES=['Y形分支体_零壁厚封闭','树状多级分支体_零壁厚封闭','主根型少量粗根分支体_零壁厚封闭','赤褐章鱼_零壁厚封闭']

def topology(mesh,faces):
 edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
 unique,count=np.unique(edges,axis=0,return_counts=True);boundary=unique[count==1]
 used=np.unique(faces);mapping=np.full(len(mesh.vertices),-1);mapping[used]=np.arange(len(used))
 graph=coo_matrix((np.ones(len(unique)*2),(np.r_[mapping[unique[:,0]],mapping[unique[:,1]]],np.r_[mapping[unique[:,1]],mapping[unique[:,0]]])),shape=(len(used),len(used))).tocsr()
 components=connected_components(graph,directed=False)[0]
 if len(boundary):
  bv=np.unique(boundary);degree=np.bincount(boundary.ravel(),minlength=len(mesh.vertices))[bv]
  bm=np.full(len(mesh.vertices),-1);bm[bv]=np.arange(len(bv));bgraph=coo_matrix((np.ones(len(boundary)*2),(np.r_[bm[boundary[:,0]],bm[boundary[:,1]]],np.r_[bm[boundary[:,1]],bm[boundary[:,0]]])),shape=(len(bv),len(bv))).tocsr()
  loops=connected_components(bgraph,directed=False)[0]
 else:degree=[];loops=0
 return {'connected_components':int(components),'boundary_edges':len(boundary),'boundary_loops':int(loops),'boundary_vertices_degree_two':bool(np.all(np.asarray(degree)==2)),'nonmanifold_edges':int(np.sum(count>2))}

def export_obj(path,v,f):
 with path.open('x',encoding='ascii') as o:
  o.write('# Original vertex coordinates retained; faces removed; no capping\n')
  for p in v:o.write('v %.17g %.17g %.17g\n'%tuple(p))
  for tri in f:o.write('f %d %d %d\n'%tuple(tri+1))

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if any(p.is_file() for p in OUT.rglob('*')):raise FileExistsError('Target must contain no files; no overwrite')
 for sub in ['模型','点云','闭合对照','点索引','预览']: (OUT/sub).mkdir(exist_ok=True)
 before={str(p):sha(p) for n in NAMES for p in [SRC/(n+'.pcd'),SRC/'原有模型'/(n+'.obj')]}
 records=[];previews=[]
 for model_i,name in enumerate(NAMES):
  obj=SRC/'原有模型'/(name+'.obj');pcd=SRC/(name+'.pcd')
  mesh=trimesh.load_mesh(obj,process=False,maintain_order=True);assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0
  v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces);data=read(pcd);xyz=np.column_stack([data[k] for k in ['x','y','z']])
  edges=mesh.edges_unique;length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
  graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(v),len(v))).tocsr()
  seed=int(np.argmin(np.linalg.norm(v-v.mean(axis=0),axis=1)));dist,pred=dijkstra(graph,directed=False,indices=seed,return_predecessors=True)
  local=np.ones(len(v),dtype=bool)
  local[edges[dist[edges[:,0]]<dist[edges[:,1]],0]]=False;local[edges[dist[edges[:,1]]<dist[edges[:,0]],1]]=False
  candidates=np.flatnonzero(local);candidates=candidates[np.argsort(dist[candidates])[::-1]]
  tips=[]
  for t in candidates:
   if all(np.linalg.norm(v[t]-v[s])>.18*np.max(mesh.extents) for s in tips):tips.append(int(t))
   if len(tips)==3:break
  assert len(tips)==3
  patches=[];removed_faces=np.zeros(len(f),bool)
  for j,tip in enumerate(tips):
   center_idx=tip;travel=0.
   # Move inward on the original surface, preserving the terminal point.
   while travel<.18 and pred[center_idx]>=0:
    nxt=int(pred[center_idx]);travel+=np.linalg.norm(v[nxt]-v[center_idx]);center_idx=nxt
   center=v[center_idx];success=False
   for radius in [.07,.05,.035,.025,.018,.012]:
    inside=np.linalg.norm(v-center,axis=1)<radius
    remove=inside[f].all(axis=1)
    if remove.sum()<6 or np.any(remove&removed_faces):continue
    test=removed_faces|remove;remaining=f[~test];top=topology(mesh,remaining)
    used=np.unique(remaining)
    if top['connected_components']!=1 or top['boundary_loops']!=j+1 or not top['boundary_vertices_degree_two'] or top['nonmanifold_edges']:continue
    if not np.array_equal(np.array([v[used].min(axis=0),v[used].max(axis=0)]),mesh.bounds):continue
    near=np.linalg.norm(xyz-center,axis=1)<radius+.005
    indices=np.flatnonzero(near);sub=trimesh.Trimesh(vertices=v,faces=f[remove],process=False)
    _,distance,_=trimesh.proximity.closest_point(sub,xyz[indices])
    # Source PCD is float32 sampled surface; exclude only points lying on removed triangles.
    deleted=indices[distance<2e-6]
    if len(deleted)<20:continue
    patches.append({'tip_vertex':tip,'tip_world_m':v[tip].tolist(),'center_vertex':int(center_idx),'center_world_m':center.tolist(),'radius_m':radius,'surface_path_inset_m':float(travel),'removed_face_indices':np.flatnonzero(remove),'removed_point_indices':deleted,'topology_after':top})
    removed_faces=test;success=True;break
   assert success,'Cannot construct validated hole for '+name
  shutil.copy2(pcd,OUT/'闭合对照'/pcd.name);shutil.copy2(obj,OUT/'闭合对照'/obj.name)
  for holes in [1,3]:
   new=name.replace('零壁厚封闭',f'零壁厚_末端附近侧面{holes}处开口')
   rf=np.unique(np.concatenate([p['removed_face_indices'] for p in patches[:holes]]));rp=np.unique(np.concatenate([p['removed_point_indices'] for p in patches[:holes]]));keep=np.ones(len(data),bool);keep[rp]=False
   keepf=np.ones(len(f),bool);keepf[rf]=False;outfaces=f[keepf];top=topology(mesh,outfaces)
   assert top['connected_components']==1 and top['boundary_loops']==holes
   outpcd=OUT/'点云'/(new+'.pcd');write(outpcd,data[keep]);assert read(outpcd).tobytes()==data[keep].tobytes()
   outobj=OUT/'模型'/(new+'.obj');export_obj(outobj,v,outfaces)
   reloaded=trimesh.load_mesh(outobj,process=False,maintain_order=True);assert np.array_equal(reloaded.vertices,v) and np.array_equal(reloaded.faces,outfaces)
   assert np.array_equal(np.array([xyz[keep].min(axis=0),xyz[keep].max(axis=0)]),np.array([xyz.min(axis=0),xyz.max(axis=0)]))
   np.savez_compressed(OUT/'点索引'/(new+'.npz'),kept_source_indices=np.flatnonzero(keep),removed_source_indices=rp,removed_source_face_indices=rf)
   desc=[{k:val for k,val in p.items() if k not in ['removed_face_indices','removed_point_indices']} for p in patches[:holes]]
   rec={'name':new,'source_model':name,'opening_type':'distal lateral surface patches; terminal tips retained; not end-cap removal','holes':holes,'reference_volume_m3':float(mesh.volume),'reference_basis':'Original complete closed OBJ enclosed volume; open mesh has no intrinsic enclosed volume','original_text_volume_m3':next(float(line.split()[1]) for line in (SRC/'各模型体积.txt').read_text(encoding='utf-8-sig').splitlines() if line.startswith(name+'\t')),'source_pcd_sha256':sha(pcd),'source_obj_sha256':sha(obj),'source_point_count':len(data),'point_count':int(keep.sum()),'removed_points':len(rp),'removed_fraction':float(len(rp)/len(data)),'removed_surface_area_m2':float(mesh.area_faces[rf].sum()),'original_surface_area_m2':float(mesh.area),'source_bounds_m':mesh.bounds.tolist(),'length_scale':1.,'nominal_source_voxel_m':.005,'color':'unchanged packed RGB from source','patches':desc,'topology':top,'point_triangle_tolerance_m':2e-6,'pcd_path':str(outpcd),'pcd_sha256':sha(outpcd),'obj_path':str(outobj),'obj_sha256':sha(outobj),'validation':{'source_subset_bit_exact':True,'source_vertex_coordinates_exact':True,'mesh_and_point_bounds_unchanged':True,'tips_retained':bool(all(np.any(outfaces==p['tip_vertex']) for p in patches[:holes]))}}
   records.append(rec);rng=np.random.default_rng(31);ix=rng.choice(len(xyz),min(30000,len(xyz)),replace=False);previews.append((new,xyz[ix],np.isin(ix,rp),np.array([p['center_world_m'] for p in patches[:holes]])))
   print('COMPLETE',new,'points',keep.sum(),'removed',len(rp),'loops',top['boundary_loops'],flush=True)
  del data,mesh,graph;gc.collect()
 assert all(sha(Path(p))==h for p,h in before.items())
 fig=plt.figure(figsize=(14,15))
 for i,(name,q,removed,centers) in enumerate(previews,1):
  ax=fig.add_subplot(4,2,i,projection='3d');ax.scatter(*q.T,c=np.where(removed[:,None],np.array([[1.,.15,.1]]),np.array([[.6,.7,.78]])),s=.4,depthshade=False);ax.scatter(*centers.T,c='red',s=18);ax.set_title(f'Model {(i+1)//2}: {1 if i%2 else 3} distal side openings',fontsize=10);ax.set_box_aspect(np.maximum(np.ptp(q,axis=0),.1));ax.view_init(25,-65);ax.tick_params(labelsize=6)
 fig.tight_layout();fig.savefig(OUT/'预览'/'开口位置预览.png',dpi=160);plt.close(fig)
 (OUT/'模型参数.json').write_text(json.dumps({'models':records,'source_files_unchanged':True,'source_sha256':before,'sampling':'No resampling; exact subset of original .005 m PCD','generation':'Delete triangles wholly within specified Euclidean ball, then source points on those triangles within 2e-6 m','reference_note':'Original complete-solid target volume is unchanged; open surface itself is not assigned a conserved enclosed volume'},ensure_ascii=False,indent=2),encoding='utf-8')
 cols=['name','source_model','holes','reference_volume_m3','original_text_volume_m3','source_point_count','point_count','removed_points','removed_fraction','removed_surface_area_m2','pcd_sha256','obj_sha256']
 with (OUT/'数据清单.csv').open('x',encoding='utf-8-sig',newline='') as file:
  w=csv.DictWriter(file,cols);w.writeheader();w.writerows([{k:r[k] for k in cols} for r in records])
 (OUT/'各模型体积.txt').write_text('\n'.join(f"{r['name']}\t{r['reference_volume_m3']:.5f} m³" for r in records)+'\n',encoding='utf-8')
 (OUT/'验证记录.json').write_text(json.dumps({'source_files_unchanged':True,'models':[{'name':r['name'],'topology':r['topology'],**r['validation']} for r in records],'segmentation_or_volume_estimator_run':False},ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'README.md').write_text('''# 多分支末端附近侧面开口配对数据

4个基础几何（Y形、树状、主根型、章鱼），各1处和3处开口，共8个PCD与8个OBJ。闭合对照保存原PCD和OBJ。颜色和坐标不变，未重新采样。原始数据目录的0.005 m为名义采样标记。

这些模型没有平面端盖。本数据在沿网格测地距离选出的远端附近移除侧面三角面片，不截短尖端；不是端盖删除，也不应与非分叉端盖实验混为同一种缺失。三处开口为一处开口的扩展，选择规则确定且不使用待评价算法或误差反馈。三角形全顶点位于指定球内时删除；PCD删除落在这些三角形上、距离小于2e-6 m的源点。孔边缘为原网格三角边界。

保证未缩放、原端点与包围盒保持、源点子集逐位一致、未新增封口。每个开放网格仍单连通，分别有1/3条边界环，孔边界顶点度为2。OBJ保留全部原顶点（可能含未使用顶点），只删除面。NPZ含从0开始的原始点及面索引。预览中的红色为删除点/开口中心，背景为原完整模型抽样，不是最终开口点云渲染。

“体积不变”指任务的完整实体参考体积不变，不表示开放曲面具有唯一体积。JSON reference_volume_m3由实际原封闭OBJ双精度计算，与旧TXT舍入值一并记录。DeepSeek请用JSON值评估恢复原完整实体体积；不要计算开放OBJ的有符号体积后当作真值。未运行分割及待评价体积算法。
''',encoding='utf-8')
 shutil.copyfile(__file__,OUT/'generate_branch_open.py');shutil.copyfile(Path(__file__).with_name('generate_end_open.py'),OUT/'generate_end_open.py')
 print('ALL_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
