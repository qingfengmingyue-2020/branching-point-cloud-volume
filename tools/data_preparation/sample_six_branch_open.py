"""Sample the closed source mesh, then remove cap-origin representatives only."""
from pathlib import Path
import json,hashlib,shutil,math,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from convert_obj_pcd import read_obj,stats
from run_branch_full_experiment import read_raw

SOURCE=Path(r'E:\多分支点云\Blender生成的模型')
DEST=Path(r'E:\多分支点云\Blender模型转成的pcd彩色点云及对应的体积文件（0.005m）')
SRCNAME='弯曲主干六侧枝实体_平面端盖_零壁厚封闭'
NAME='弯曲主干六侧枝实体_零壁厚_全部末端开口'
OBJ=SOURCE/(SRCNAME+'.obj');META=SOURCE/'弯曲主干六侧枝实体_建模资料'/'模型参数与端盖索引.json'
PCD=DEST/(NAME+'.pcd');SUP=DEST/(NAME+'_采样资料')
STEP=.005;SEED=2026110602;RGB=[74,144,215]
assert DEST.is_dir() and not PCD.exists() and not SUP.exists() and not (DEST/(NAME+'_参考体积.txt')).exists(),'Output conflict'
SUP.mkdir()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta=json.loads(META.read_text(encoding='utf-8'));sourcehash=sha(OBJ)
assert sourcehash==meta[SRCNAME]['.obj']
v,_,f=read_obj(OBJ);area,volume=stats(v,f)
assert abs(volume-meta['closed_reference_volume_m3'])<1e-8
cap=np.zeros(len(f),dtype=bool);port=np.zeros(len(f),dtype=np.int8)
for p in meta['ports']:
 cap[p['face_indices_zero_based']]=True;port[p['face_indices_zero_based']]=p['port_id']
openfaces=f[~cap]
open_obj=SOURCE/(NAME+'.obj')
ov,_,of=read_obj(open_obj)
assert np.array_equal(ov,v) and np.array_equal(of,openfaces)
edges=np.sort(np.concatenate([openfaces[:,[0,1]],openfaces[:,[1,2]],openfaces[:,[2,0]]]),axis=1)
unique,counts=np.unique(edges,axis=0,return_counts=True);assert np.all(counts<=2)
boundary=unique[counts==1];rimvertices=np.unique(boundary)
assert np.all(np.bincount(boundary.ravel(),minlength=len(v))[rimvertices]==2)
rg=coo_matrix((np.ones(2*len(boundary)),(np.r_[boundary[:,0],boundary[:,1]],np.r_[boundary[:,1],boundary[:,0]])),shape=(len(v),len(v))).tocsr()[rimvertices][:,rimvertices]
assert connected_components(rg,directed=False)[0]==8

origin=v.min(0)-STEP*.1;dims=np.ceil((v.max(0)-origin)/STEP).astype(np.int64)+2
def keys(x):
 q=np.floor((x.astype(np.float64)-origin)/STEP).astype(np.int64)
 return (q[:,0]*dims[1]+q[:,1])*dims[2]+q[:,2]
rim=[]
for a,b in boundary:
 length=np.linalg.norm(v[b]-v[a]);n=max(2,int(math.ceil(length/(STEP*.4)))+1)
 rim.extend(v[a]+np.linspace(0,1,n)[:,None]*(v[b]-v[a]))
rim=np.asarray(rim,dtype=np.float32);rimkeys=keys(rim)
_,ix=np.unique(rimkeys,return_index=True);points=rim[ix];faceids=np.full(len(points),-1,np.int32)
tri=v[f];areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
cdf=np.cumsum(areas);rng=np.random.default_rng(SEED)
budget=int(math.ceil(area/STEP**2*32));progress=[]
for start in range(0,budget,500000):
 n=min(500000,budget-start);fi=np.searchsorted(cdf,rng.random(n)*cdf[-1]);t=tri[fi]
 u=np.sqrt(rng.random(n));w=rng.random(n)
 xyz=((1-u)[:,None]*t[:,0]+(u*(1-w))[:,None]*t[:,1]+(u*w)[:,None]*t[:,2]).astype(np.float32)
 combined=np.concatenate([points,xyz]);ids=np.concatenate([faceids,fi.astype(np.int32)])
 _,keep=np.unique(keys(combined),return_index=True);points=combined[keep];faceids=ids[keep]
 progress.append({'candidates_processed':start+n,'closed_representatives':len(points)})
 print('SAMPLE',start+n,budget,len(points),flush=True)
isrim=faceids<0;iscap=np.zeros(len(points),bool);iscap[~isrim]=cap[faceids[~isrim]]
selected=np.flatnonzero(~iscap);xyz=points[selected];sources=faceids[selected]
assert np.all(~cap[sources[sources>=0]]) and np.isfinite(xyz).all()
assert len(np.unique(xyz,axis=0))==len(xyz)
assert set(keys(xyz[isrim[selected]]))==set(rimkeys)
assert np.allclose(xyz.min(0),points.min(0),atol=2e-7,rtol=0) and np.allclose(xyz.max(0),points.max(0),atol=2e-7,rtol=0)
dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]);rec=np.empty(len(xyz),dt)
for j,k in enumerate('xyz'):rec[k]=xyz[:,j]
color=(RGB[0]<<16)|(RGB[1]<<8)|RGB[2];rec['rgb']=color
header=f'# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH {len(rec)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(rec)}\nDATA binary\n'
with PCD.open('xb') as h:h.write(header.encode('ascii'));rec.tofile(h)
back=read_raw(PCD);assert len(back)==len(rec) and all(np.array_equal(back[k],rec[k]) for k in dt.names)
np.savez_compressed(SUP/'原始面与配对点索引.npz',source_face_indices=sources,closed_sample_indices=selected,rim_point_mask=isrim[selected],removed_closed_sample_indices=np.flatnonzero(iscap),removed_source_face_indices=faceids[iscap])
nnids=rng.choice(len(xyz),size=min(10000,len(xyz)),replace=False)
dist=cKDTree(xyz).query(xyz[nnids],k=2,workers=-1)[0][:,1]
import open3d as o3d
mesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v.astype(np.float32)),o3d.core.Tensor(openfaces.astype(np.int32)))
scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(mesh)
sampled=xyz[rng.choice(len(xyz),size=min(3000,len(xyz)),replace=False)]
surface_dist=scene.compute_distance(o3d.core.Tensor(sampled)).numpy();assert surface_dist.max()<2e-6
deleted=[]
for p in meta['ports']:
 pid=p['port_id'];deleted.append({'port_id':pid,'plane_point_m':p['plane_point_m'],'outward_normal':p['outward_normal'],'area_m2':p['area_m2'],'deleted_cap_representatives':int(np.sum(port[faceids[iscap]]==pid))})
record={'name':NAME,'input_obj':str(OBJ),'input_obj_sha256':sourcehash,'open_obj':str(open_obj),'open_obj_sha256':sha(open_obj),'source_metadata':str(META),'source_metadata_sha256':sha(META),'output_pcd':str(PCD),'pcd_sha256':sha(PCD),'units':'m','nominal_voxel_width_m':STEP,'random_seed':SEED,'rgb':RGB,'sampling':'32x area-weighted triangle candidates; one actual surface sample per 3D voxel; rim representatives have priority; only cap-origin representatives removed after closed sampling','candidate_count':budget,'closed_virtual_sample_count':len(points),'open_point_count':len(xyz),'removed_cap_point_count':int(iscap.sum()),'rim_point_count':int(isrim[selected].sum()),'port_count':8,'ports':deleted,'bounds_m':[xyz.min(0).tolist(),xyz.max(0).tolist()],'nearest_neighbor_quantiles_m':dict(zip(['p01','p05','p50','p95','p99'],np.quantile(dist,[.01,.05,.5,.95,.99]).tolist())),'nn_query_count':len(nnids),'max_sampled_point_to_open_mesh_distance_m':float(surface_dist.max()),'surface_distance_query_count':len(sampled),'reference_volume_m3':volume,'reference_basis':'Unrounded complete closed source OBJ mesh volume; open shell has no standalone enclosed-volume reference','voxel_origin_m':origin.tolist(),'progress':progress,'checks':{'source_unchanged':sha(OBJ)==sourcehash,'open_mesh_boundary_loops':8,'cap_source_points_absent':True,'rim_voxels_preserved':True,'virtual_closed_open_exact_point_subset':True,'virtual_closed_open_bounds_match':True,'binary_pcd_reread_exact_xyz_rgb':True,'unique_points':True,'finite_points':True},'limitations':'0.005 m is nominal voxel width, not a guaranteed minimum spacing; finite random oversampling does not guarantee every intersected surface voxel is sampled. No segmentation or volume estimation performed.'}
(SUP/'采样参数与验证.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
(DEST/(NAME+'_参考体积.txt')).write_text(f'{NAME}\nComplete closed target volume: {volume:.5f} m³\nFull precision: {volume!r} m³\nAll eight terminal caps removed; reference remains the complete closed source mesh.\n',encoding='utf-8')
shutil.copy2(__file__,SUP/Path(__file__).name)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig=plt.figure(figsize=(8,7));ax=fig.add_subplot(projection='3d');show=xyz[rng.choice(len(xyz),min(90000,len(xyz)),replace=False)]
ax.scatter(*show.T,s=.25,c=[np.array(RGB)/255],depthshade=False,rasterized=True)
ax.set_box_aspect([2,1.5,2.4]);ax.view_init(24,-65);ax.set_axis_off();ax.set_title('Curved trunk with 6 side branches | all 8 caps removed')
fig.tight_layout();fig.savefig(SUP/'开口点云预览.png',dpi=200);plt.close(fig)
print('COMPLETE',json.dumps({k:record[k] for k in ['output_pcd','open_point_count','removed_cap_point_count','rim_point_count','reference_volume_m3']},ensure_ascii=False),flush=True)
