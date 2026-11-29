from pathlib import Path
import numpy as np,open3d as o3d,json,csv,hashlib,math,time,gc,shutil
from scipy.spatial import cKDTree
SRC=Path(r'E:\实测点云\Stanford 3D Scanning Repository\归一化模型');OUT=SRC.parent/'归一化点云';H=.003
CASES=[('bunny',[55,157,205]),('drill bit',[228,166,53]),('Happy Buddha',[175,115,192]),('Dragon',[69,169,128]),('Armadillo',[224,119,88]),('lucy',[101,132,198])]
OUT.mkdir(parents=True,exist_ok=True)
for name,_ in CASES:
 for suffix in ['.pcd','_采样资料.npz','_参数.json']:
  if suffix!='.pcd' and (OUT/(name+suffix)).exists():raise FileExistsError(name+suffix)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def topology(v,f,name):
 nv=len(v);nt=len(f);path=OUT/('_edge_work_'+name+'.bin');a=np.memmap(path,mode='w+',dtype=np.uint64,shape=(nt*3,))
 for start in range(0,nt,300000):
  q=f[start:start+300000].astype(np.uint64)
  for j,(x,y) in enumerate([(0,1),(1,2),(2,0)]):
   mn=np.minimum(q[:,x],q[:,y]);mx=np.maximum(q[:,x],q[:,y]);a[3*start+j:3*(start+len(q)):3]=(mn*nv+mx)*2+(q[:,x]<q[:,y])
 a.flush();a.sort();a.flush()
 totals={'boundary_edges':0,'nonmanifold_edges':0,'inconsistent_two_face_edges':0,'unique_edges':0};pending=None
 def tally(count,sums):
  totals['unique_edges']+=len(count);totals['boundary_edges']+=int(np.count_nonzero(count==1));totals['nonmanifold_edges']+=int(np.count_nonzero(count>2));totals['inconsistent_two_face_edges']+=int(np.count_nonzero((count==2)&(sums!=1)))
 for st in range(0,len(a),1000000):
  z=np.array(a[st:st+1000000]);keys=z>>1;ix=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1];count=np.diff(np.r_[ix,len(z)]);sums=np.add.reduceat((z&1).astype(np.int64),ix);uk=keys[ix]
  if pending is not None:
   if int(uk[0])==pending[0]:count[0]+=pending[1];sums[0]+=pending[2]
   else:tally(np.array([pending[1]]),np.array([pending[2]]))
  tally(count[:-1],sums[:-1]);pending=(int(uk[-1]),int(count[-1]),int(sums[-1]))
 if pending:tally(np.array([pending[1]]),np.array([pending[2]]))
 del a;path.unlink();return totals
records=[]
for i,(name,rgb) in enumerate(CASES):
 p=SRC/(name+'.ply');digest=sha(p);print('LOAD',name,flush=True);mesh=o3d.io.read_triangle_mesh(str(p));v=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles);assert len(v) and len(f) and np.isfinite(v).all()
 lo=v.min(0);hi=v.max(0);center=(lo+hi)/2;areas=np.empty(len(f),np.float64);signed=0.;degen=0
 for st in range(0,len(f),200000):
  t=v[f[st:st+200000]];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(cross,axis=1)*.5;areas[st:st+len(t)]=ar;degen+=int(np.count_nonzero(ar<=1e-20));q=t-center;signed+=np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6
 area=float(areas.sum());print('TOPOLOGY',name,len(v),len(f),flush=True);checks=topology(v,f,name);checks['degenerate_faces']=degen
 closed=checks['boundary_edges']==0 and checks['nonmanifold_edges']==0 and checks['inconsistent_two_face_edges']==0 and degen==0
 cdf=np.cumsum(areas);origin=lo-H*.1;dims=np.ceil((hi-origin)/H).astype(np.int64)+2;seen=np.zeros(int(np.prod(dims)),dtype=bool)
 rng=np.random.default_rng(2026110700+i);budget=int(math.ceil(area/H**2*32));ps=[];fs=[];bs=[]
 print('SAMPLE',name,'candidates',budget,'area',area,'checks',checks,flush=True)
 for st in range(0,budget,400000):
  n=min(400000,budget-st);fi=np.searchsorted(cdf,rng.random(n)*area);t=v[f[fi]];u=np.sqrt(rng.random(n));w=rng.random(n);b=np.column_stack((1-u,u*(1-w),u*w));xyz=np.einsum('ni,nij->nj',b,t).astype(np.float32)
  ij=np.floor((xyz.astype(float)-origin)/H).astype(np.int64);assert (ij>=0).all() and (ij<dims).all();keys=(ij[:,0]*dims[1]+ij[:,1])*dims[2]+ij[:,2]
  unique,idx=np.unique(keys,return_index=True);keep=~seen[unique];idx=idx[keep];seen[unique[keep]]=True;ps.append(xyz[idx]);fs.append(fi[idx].astype(np.int32));bs.append(b[idx])
  if st%(400000*20)==0:print('PROGRESS',name,st+n,budget,flush=True)
 del seen,cdf,areas
 points=np.concatenate(ps);faces=np.concatenate(fs);bary=np.concatenate(bs);del ps,fs,bs
 assert np.isfinite(points).all();assert len(np.unique(points,axis=0))==len(points)
 test=np.random.default_rng(88).choice(len(points),min(10000,len(points)),replace=False);expected=np.einsum('ni,nij->nj',bary[test],v[f[faces[test]]]);residual=float(np.linalg.norm(expected-points[test],axis=1).max());assert residual<2e-6
 nn=cKDTree(points).query(points[test],k=2,workers=2)[0][:,1];nnstats=dict(zip(['p05','p50','p95'],map(float,np.quantile(nn,[.05,.5,.95]))))
 finalpc=OUT/(name+'.pcd');work=Path(r'D:\stanford_sampling_work');work.mkdir(exist_ok=True);pc=work/(name.replace(' ','_')+'.pcd');dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]);data=np.empty(len(points),dt)
 for j,k in enumerate('xyz'):data[k]=points[:,j]
 color=(rgb[0]<<16)|(rgb[1]<<8)|rgb[2];data['rgb']=color
 header=f'# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n'
 with pc.open('wb') as stream:stream.write(header.encode('ascii'));data.tofile(stream)
 reread=o3d.io.read_point_cloud(str(pc));assert np.array_equal(np.asarray(reread.points),points.astype(float));assert np.allclose(np.asarray(reread.colors),np.array(rgb)/255);del reread,data
 if finalpc.exists():assert sha(finalpc)==sha(pc),'Existing point cloud differs'
 else:shutil.copyfile(pc,finalpc)
 pc=finalpc
 np.savez_compressed(OUT/(name+'_采样资料.npz'),source_triangle_indices=faces,barycentric_weights=bary)
 meta={'name':name,'source_model':str(p),'source_sha256':digest,'source_vertices':len(v),'source_triangles':len(f),'unit':'m in normalized experimental coordinates','source_bbox_min':lo.tolist(),'source_bbox_max':hi.tolist(),'nominal_voxel_width_m':H,'candidate_multiplier':32,'candidate_count':budget,'seed':2026110700+i,'point_count':len(points),'rgb':rgb,'surface_area_m2':area,'signed_mesh_volume_diagnostic_m3':float(signed),'candidate_reference_mesh_volume_m3':abs(float(signed)) if closed else None,'reference_status':'candidate_only_closed_edges_consistent_winding_self_intersection_not_checked' if closed else 'invalid_as_closed_volume_reference','volume_target':'sampled reconstruction geometry, not independently measured physical truth','mesh_checks':checks,'checks_not_performed':['self_intersection','connected_components','full orientability proof'],'sample_surface_residual_max_m':residual,'nearest_neighbor_distance_sample':nnstats,'pcd_sha256':sha(pc),'source_unchanged':sha(p)==digest,'sampling':'area weighted barycentric sampling; first actual candidate per voxel; no centroid interpolation; nominal width is not minimum pairwise distance'}
 assert meta['source_unchanged'];(OUT/(name+'_参数.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');records.append(meta)
 # Save a deterministic lightweight view of the actual output points.
 np.savez_compressed(OUT/('_preview_'+name+'.npz'),points=points[test],rgb=np.array(rgb))
 print('DONE',name,len(points),'signedV',signed,'reference_candidate',closed,flush=True)
 del mesh,v,f,points,faces,bary;gc.collect()
with (OUT/'数据清单.csv').open('x',encoding='utf-8-sig',newline='') as stream:
 keys=['name','point_count','nominal_voxel_width_m','seed','rgb','signed_mesh_volume_diagnostic_m3','candidate_reference_mesh_volume_m3','reference_status','source_sha256','pcd_sha256'];w=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(records)
lines=['Stanford归一化模型采样点云体积信息','单位：归一化实验坐标m；体积m³，不代表原实体物理尺寸。','体积来自源三角网格，不是待评价算法估计值，也不是独立实测真值。','未补洞、未修补朝向或网格。边界/非流形/朝向检查不通过者不提供有效参考体积。','仅通过边检查者仍是候选参考：尚未检查自交、连通性和完整流形性，不能视为已完成可靠性认证。','']
for m in records:
 c=m['mesh_checks'];lines.extend([m['name']+f"：{m['point_count']:,}点",f"有符号网格体积诊断值：{m['signed_mesh_volume_diagnostic_m3']:.5f} m³",'候选参考网格体积：'+(f"{m['candidate_reference_mesh_volume_m3']:.5f} m³（待自交等进一步核验）" if m['candidate_reference_mesh_volume_m3'] is not None else '不适用；网格未通过封闭性/朝向边检查，诊断数值不得作真值'),f"边界边={c['boundary_edges']}，非流形边={c['nonmanifold_edges']}，朝向不一致双面边={c['inconsistent_two_face_edges']}，退化面={c['degenerate_faces']}",''])
(OUT/'各点云体积信息.txt').write_text('\n'.join(lines),encoding='utf-8-sig');(OUT/'验证记录.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8');shutil.copyfile(__file__,OUT/'生成点云.py')
print('ALL_COMPLETE',len(records),flush=True)
