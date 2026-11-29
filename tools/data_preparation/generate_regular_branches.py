"""Boolean-union branch solids and exact paired end-cap deletion datasets."""
from pathlib import Path
import json,csv,shutil,struct,subprocess,tempfile,gc,sys,math
import numpy as np
import trimesh
import scipy
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from resample_003m import compile_helper,point_triangle_distance,sha,PCD_DTYPE,POINT_DTYPE,pcd_read
import open3d as o3d

OUT=Path(r'E:\多分支点云_开口\规则多分支端盖开口_v1')
BLENDER=Path(r'C:\Users\DELL\AppData\Local\Programs\Blender\blender-5.2.2-windows-x64\blender.exe')
HERE=Path(__file__).resolve().parent
H=.003
SEED=2026103100

def spec():
 models=[]
 models.append({'name':'01_Y形','rgb':[43,155,194],'segments':[( [0,0,0],[0,0,1.2],.2),([0,0,1.2],[.9,0,2.4],.2),([0,0,1.2],[-.9,0,2.4],.2)],'caps':[([0,0,0],[0,0,-1],.2),([.9,0,2.4],[.6,0,.8],.2),([-.9,0,2.4],[-.6,0,.8],.2)],'single':1})
 models.append({'name':'02_十字交叉型','rgb':[157,107,201],'segments':[([-1.4,0,0],[1.4,0,0],.2),([0,0,-1.4],[0,0,1.4],.2)],'caps':[([-1.4,0,0],[-1,0,0],.2),([1.4,0,0],[1,0,0],.2),([0,0,-1.4],[0,0,-1],.2),([0,0,1.4],[0,0,1],.2)],'single':3})
 seg=[([0,0,0],[0,0,1.4],.22)];caps=[([0,0,0],[0,0,-1],.22)]
 for x in [1,-1]:
  junction=[x*.7,0,2.3];seg.append(([0,0,1.4],junction,.15))
  for y in [1,-1]:
   tip=[x*1.15,y*.35,3.1];seg.append((junction,tip,.09));direction=np.array(tip)-junction;direction=direction/np.linalg.norm(direction);caps.append((tip,direction.tolist(),.09))
 models.append({'name':'03_树状','rgb':[51,165,112],'segments':seg,'caps':caps,'single':1})
 seg=[([0,0,0],[0,0,3],.22)];caps=[([0,0,0],[0,0,-1],.22),([0,0,3],[0,0,1],.22)]
 for z,tip,r in [(.7,[1,0,.35],.12),(1.3,[0,.9,.95],.10),(1.9,[-.8,0,1.55],.08),(2.5,[0,-.7,2.15],.07)]:
  start=[0,0,z];seg.append((start,tip,r));direction=np.array(tip)-start;caps.append((tip,(direction/np.linalg.norm(direction)).tolist(),r))
 models.append({'name':'04_主根型','rgb':[224,151,57],'segments':seg,'caps':caps,'single':2})
 return models

def union(spec,n):
 parts=[];internal_starts=[]
 for i,(a,b,r) in enumerate(spec['segments']):
  a=np.array(a,float);b=np.array(b,float);d=(b-a)/np.linalg.norm(b-a)
  # Extend only internal starts into their parent solid; terminal planes unchanged.
  internal=i>0 and spec['name']!='02_十字交叉型'
  start=a-.5*r*d if internal else a
  internal_starts.append(start.tolist())
  parts.append(trimesh.creation.cylinder(radius=r,segment=np.array([start,b]),sections=n))
 mesh=trimesh.boolean.union(parts,engine='manifold',check_volume=True)
 assert isinstance(mesh,trimesh.Trimesh) and mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0
 assert len(mesh.split(only_watertight=False))==1
 return mesh,internal_starts

def topology(v,f):
 edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);edges,c=np.unique(edges,axis=0,return_counts=True)
 used=np.unique(f);mp=np.full(len(v),-1);mp[used]=np.arange(len(used));e=mp[edges]
 graph=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(used),len(used))).tocsr()
 b=edges[c==1];loops=0;degree_ok=True
 if len(b):
  u=np.unique(b);mpb=np.full(len(v),-1);mpb[u]=np.arange(len(u));be=mpb[b];bg=coo_matrix((np.ones(2*len(be)),(np.r_[be[:,0],be[:,1]],np.r_[be[:,1],be[:,0]])),shape=(len(u),len(u))).tocsr();loops=connected_components(bg,directed=False)[0];degree_ok=bool(np.all(np.bincount(b.ravel(),minlength=len(v))[u]==2))
 return {'connected_components':int(connected_components(graph,directed=False)[0]),'boundary_edges':len(b),'boundary_loops':int(loops),'boundary_degree_two':degree_ok,'nonmanifold_edges':int(np.sum(c>2))}

def write_obj(p,v,f,rgb):
 with p.open('x',encoding='ascii') as stream:
  stream.write('# metre units; one outer surface, zero wall thickness; RGB\n')
  for q in v:stream.write('v %.17g %.17g %.17g %.9f %.9f %.9f\n'%(*q,*(np.array(rgb)/255)))
  for t in f:stream.write('f %d %d %d\n'%tuple(t+1))

def write_pcd(p,data):
 n=len(data);header=f'# metre units; pure RGB; surface only\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n'
 with p.open('xb') as file:file.write(header.encode('ascii'));data.tofile(file)

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if any(OUT.iterdir()):raise FileExistsError('Refusing to overwrite existing dataset')
 for folder in ['模型','点云','参数与参考体积','预览','生成脚本']:(OUT/folder).mkdir()
 records=[];jobs=[];previews=[];all_caps=[]
 with tempfile.TemporaryDirectory(prefix='regular_branch_') as tmp:
  work=Path(tmp);exe,compiler=compile_helper(work)
  for index,s in enumerate(spec()):
   print('UNION',s['name'],512,flush=True);coarse,_=union(s,512);fine,starts=union(s,1024)
   change=abs(fine.volume-coarse.volume)/abs(fine.volume);resolution=1024;history=[{'coarse_sections':512,'fine_sections':1024,'relative_volume_change':float(change)}]
   while change>1e-4:
    coarse=fine;resolution*=2;assert resolution<=8192;fine,starts=union(s,resolution);change=abs(fine.volume-coarse.volume)/fine.volume;history.append({'coarse_sections':resolution//2,'fine_sections':resolution,'relative_volume_change':float(change)})
   # Canonical float32 is exactly representable in Blender and binary PCD.
   v=np.asarray(fine.vertices).astype(np.float32).astype(float);shift=np.array([0.,0.,-v[:,2].min()]);v=(v+shift).astype(np.float32).astype(float);f=np.array(fine.faces,dtype=np.int32)
   mesh=trimesh.Trimesh(vertices=v,faces=f,process=False)
   regularization=None
   if np.any(mesh.area_faces==0):
    import manifold3d
    clean=manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.asarray(fine.vertices,dtype=np.float32),tri_verts=np.asarray(fine.faces,dtype=np.uint32))).simplify(1e-8).to_mesh()
    v=np.asarray(clean.vert_properties)[:,:3].astype(float);shift=np.array([0.,0.,-v[:,2].min()]);v=(v+shift).astype(np.float32).astype(float);f=np.asarray(clean.tri_verts,dtype=np.int32)
    mesh=trimesh.Trimesh(vertices=v,faces=f,process=False);regularization={'method':'Manifold simplify at maximum of requested 1e-8 m and native numerical tolerance; removes degenerate boolean intersection slivers before float32 serialization','relative_volume_change':float(abs(mesh.volume-fine.volume)/fine.volume)}
    assert regularization['relative_volume_change']<1e-4
   assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0 and np.all(mesh.area_faces>0)
   volume=float(mesh.volume);caplabels=np.full(len(f),-1,dtype=np.int32);caps=[];rims=[]
   for capid,(center,normal,radius) in enumerate(s['caps']):
    center=np.array(center)+shift;normal=np.array(normal,float);normal/=np.linalg.norm(normal)
    distances=np.einsum('fvi,i->fv',v[f]-center,normal);mask=(np.max(np.abs(distances),axis=1)<8e-7)&((mesh.face_normals@normal)>.99999)
    assert mask.sum()>10 and not np.any(caplabels[mask]>=0);caplabels[mask]=capid
    cf=f[mask];edges=np.sort(np.concatenate([cf[:,[0,1]],cf[:,[1,2]],cf[:,[2,0]]]),axis=1);edges,count=np.unique(edges,axis=0,return_counts=True);rim=np.unique(edges[count==1]);assert len(rim)>=resolution
    rims.append(rim);caps.append({'cap_id':capid,'center_m':center.tolist(),'outward_normal':normal.tolist(),'radius_m':radius,'face_count':int(mask.sum()),'rim_vertex_count':len(rim),'area_m2':float(mesh.area_faces[mask].sum())})
    assert math.isclose(mesh.area_faces[mask].sum(),np.pi*radius**2,rel_tol=1e-4)
   print('MESH_OK',s['name'],'volume',volume,'caps',[c['face_count'] for c in caps],'sections',resolution,flush=True)
   binary=work/'mesh.bin';sample=work/'sample.bin';seed=SEED+index
   with binary.open('wb') as file:file.write(struct.pack('<QQdQ',len(v),len(f),H,seed));v.astype('<f8').tofile(file);f.astype('<i4').tofile(file)
   run=subprocess.run([str(exe),str(binary),str(sample)],capture_output=True,text=True);assert run.returncode==0,run.stderr;print(run.stdout,flush=True)
   with sample.open('rb') as file:header=struct.unpack('<8sQ3d3QQd',file.read(80))
   raw=np.fromfile(sample,dtype=POINT_DTYPE,offset=80);assert len(raw)==header[1]
   xyz=np.column_stack([raw[k] for k in ['x','y','z']]);sourceface=raw['face'].copy();pointcap=np.full(len(raw),-1,dtype=np.int32);valid=sourceface>=0;pointcap[valid]=caplabels[sourceface[valid]]
   vertex_samples=np.flatnonzero(~valid)
   if len(vertex_samples):
    vertex_ids=cKDTree(v).query(xyz[vertex_samples])[1]
    for capid in range(len(caps)):
     interior=np.setdiff1d(np.unique(f[caplabels==capid]),rims[capid]);pointcap[vertex_samples[np.isin(vertex_ids,interior)]]=capid
   rimids=np.unique(np.concatenate(rims));required=v[rimids].astype(np.float32)
   # Guarantee all cap circle vertices survive every version, outside voxel selection.
   existing=set(xyz.view('V12').ravel().tolist());add=np.array([i for i,q in enumerate(required.view('V12').ravel().tolist()) if q not in existing],dtype=int)
   xyz=np.concatenate([xyz,required[add]]);sourceface=np.r_[sourceface,np.full(len(add),-2,np.int32)];pointcap=np.r_[pointcap,np.full(len(add),-1,np.int32)]
   # Any selected original rim vertex is also kept regardless of assigned incident face.
   rimkeys=set(required.view('V12').ravel().tolist());onrim=np.array([q in rimkeys for q in xyz.view('V12').ravel().tolist()]);pointcap[onrim]=-1
   assert len(np.unique(xyz.view('V12').ravel()))==len(xyz) and np.isfinite(xyz).all()
   rgb=s['rgb'];packed=(rgb[0]<<16)|(rgb[1]<<8)|rgb[2];data=np.empty(len(xyz),dtype=PCD_DTYPE)
   for k,c in enumerate(['x','y','z']):data[c]=xyz[:,k]
   data['rgb']=packed
   rng=np.random.default_rng(seed);sampleidx=rng.choice(len(xyz),min(4096,len(xyz)),replace=False);sf=sourceface[sampleidx];d=np.zeros(len(sampleidx));positive=sf>=0
   d[positive]=point_triangle_distance(xyz[sampleidx[positive]].astype(float),v[f[sf[positive]]]);d[~positive]=cKDTree(v).query(xyz[sampleidx[~positive]])[0];assert d.max()<1e-6
   nn=cKDTree(xyz).query(xyz[rng.choice(len(xyz),min(50000,len(xyz)),replace=False)],k=2,workers=4)[0][:,1];nnq={str(q):float(np.quantile(nn,q)) for q in [0,.01,.05,.5,.95,.99,1]}
   for mode,removed in [('闭合',[]),('单端开口',[s['single']]),('全部末端开口',list(range(len(caps))))]:
    name=s['name']+'_零壁厚_'+mode;keep=~np.isin(pointcap,removed);keepfaces=~np.isin(caplabels,removed);outfaces=f[keepfaces];out=data[keep];top=topology(v,outfaces)
    assert top['connected_components']==1 and top['boundary_loops']==len(removed) and top['boundary_degree_two'] and top['nonmanifold_edges']==0
    used=np.unique(outfaces);assert np.array_equal(np.array([v[used].min(axis=0),v[used].max(axis=0)]),mesh.bounds)
    observed=np.array([xyz[keep].min(axis=0),xyz[keep].max(axis=0)]);assert np.array_equal(observed,np.array([xyz.min(axis=0),xyz.max(axis=0)]))
    pcd=OUT/'点云'/(name+'.pcd');write_pcd(pcd,out);back=pcd_read(pcd);assert back.tobytes()==out.tobytes();back._mmap.close()
    ascii_pcd=work/'check.pcd';shutil.copyfile(pcd,ascii_pcd);cloud=o3d.io.read_point_cloud(str(ascii_pcd));assert np.array_equal(np.asarray(cloud.points),xyz[keep].astype(float));assert np.all(np.rint(np.asarray(cloud.colors)*255)==rgb);del cloud
    obj=OUT/'模型'/(name+'.obj');write_obj(obj,v,outfaces,rgb);reload=trimesh.load_mesh(obj,process=False,maintain_order=True);assert np.array_equal(reload.vertices,v) and np.array_equal(reload.faces,outfaces)
    capcoverage={str(c['cap_id']):int(np.sum(pointcap[keep]==c['cap_id'])) for c in caps}
    assert all((capcoverage[str(c['cap_id'])]==0 if c['cap_id'] in removed else capcoverage[str(c['cap_id'])]>100) for c in caps)
    indices=OUT/'参数与参考体积'/(name+'_索引.npz');np.savez_compressed(indices,kept_source_indices=np.flatnonzero(keep),removed_source_indices=np.flatnonzero(~keep),kept_source_face_indices=np.flatnonzero(keepfaces),removed_source_face_indices=np.flatnonzero(~keepfaces))
    state=OUT/'生成脚本'/(name+'_mesh.npz');np.savez_compressed(state,vertices=v.astype(np.float32),faces=outfaces)
    blend=OUT/'模型'/(name+'.blend');jobs.append({'name':name,'npz':str(state),'blend':str(blend),'rgb':rgb,'volume':volume,'open_count':len(removed),'validation':str(OUT/'参数与参考体积'/'Blender回读验证.json')})
    rec={'name':name,'family':s['name'],'variant':mode,'open_ends':len(removed),'removed_cap_ids':removed,'reference_volume_m3':volume,'reference_basis':'Complete original closed boolean union mesh; not an intrinsic volume of the open surface','analytic_volume_m3':None,'point_count':len(out),'closed_point_count':len(data),'removed_point_count':int((~keep).sum()),'wall_thickness_m':0.,'units':'m','translation_m':shift.tolist(),'bounds_m':mesh.bounds.tolist(),'point_bounds_m':observed.tolist(),'segments_before_translation':s['segments'],'internal_segment_starts_before_translation':starts,'caps':caps,'color_rgb':rgb,'sampling':{'nominal_voxel_m':H,'random_seed':seed,'candidate_density_per_area_voxel':20,'random_candidates':header[-2],'strategy':'Area-weighted surface sampling + sparse voxel representative + mandatory shared rim vertices','extra_rim_points':len(add),'strict_equal_spacing':False,'nearest_neighbor_quantiles_m':nnq,'nearest_neighbor_query_sample':min(50000,len(xyz))},'resolution':resolution,'convergence':history,'topology':top,'cap_interior_point_counts':capcoverage,'source_subset_exact':True,'source_point_index_file':str(indices),'pcd_file':str(pcd),'pcd_sha256':sha(pcd),'obj_file':str(obj),'obj_sha256':sha(obj),'blend_file':str(blend),'maximum_sampled_surface_distance_m':float(d.max()),'mesh_float32_volume_relative_change':float(abs(volume-fine.volume)/fine.volume)}
    rec['numerical_mesh_regularization']=regularization;records.append(rec)
    ix=rng.choice(len(out),min(22000,len(out)),replace=False);previews.append((name,xyz[keep][ix],rgb,caps,removed,v,f,caplabels))
    print('VARIANT_OK',name,len(out),'holes',len(removed),flush=True)
   np.savez_compressed(OUT/'参数与参考体积'/(s['name']+'_闭合采样来源.npz'),source_face_indices=sourceface,cap_ids=pointcap,rim_point_indices=np.flatnonzero(onrim),face_cap_ids=caplabels)
   gc.collect()
  manifest=OUT/'生成脚本'/'blender_jobs.json';manifest.write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8')
  print('BLENDER_SAVE_START',flush=True)
  with (OUT/'参数与参考体积'/'Blender后台日志.txt').open('w',encoding='utf-8') as log:
   run=subprocess.run([str(BLENDER),'--background','--factory-startup','--python',str(HERE/'regular_branch_blender.py'),'--',str(manifest)],stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,'Blender failed; inspect log'
  checks=json.loads((OUT/'参数与参考体积'/'Blender回读验证.json').read_text(encoding='utf-8'));assert len(checks)==12
  for r in records:r['blend_sha256']=sha(Path(r['blend_file']))
  # Overall views and per-port closeups show actual surviving triangles.
  from mpl_toolkits.mplot3d.art3d import Poly3DCollection
  fig=plt.figure(figsize=(15,16))
  for i,(name,q,rgb,caps,removed,v,f,cl) in enumerate(previews,1):
   ax=fig.add_subplot(4,3,i,projection='3d');ax.scatter(*q.T,c=np.array(rgb)[None,:]/255,s=.45,depthshade=False);ax.set_title(name.replace('零壁厚_',''),fontproperties='Microsoft YaHei',fontsize=9);ax.set_box_aspect(np.maximum(np.ptp(q,axis=0),.1));ax.view_init(23,-65);ax.tick_params(labelsize=6)
  fig.tight_layout();fig.savefig(OUT/'预览'/'12组整体预览.png',dpi=170);plt.close(fig)
  for name,q,rgb,caps,removed,v,f,cl in previews:
   if not removed:continue
   fig=plt.figure(figsize=(4*len(removed),4))
   for j,capid in enumerate(removed,1):
    c=caps[capid];center=np.array(c['center_m']);normal=np.array(c['outward_normal']);r=c['radius_m'];valid=~np.isin(cl,removed)
    clipped=trimesh.intersections.slice_mesh_plane(trimesh.Trimesh(v,f[valid],process=False),plane_normal=normal,plane_origin=center-normal*r,cap=False)
    local=np.linalg.norm(clipped.triangles_center-center,axis=1)<2*r
    ax=fig.add_subplot(1,len(removed),j,projection='3d');polys=Poly3DCollection(clipped.triangles[local],facecolors=np.array(rgb)/255,edgecolors='none');ax.add_collection3d(polys)
    for a,setlim in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):setlim(center[a]-1.3*r,center[a]+1.3*r)
    elev=np.degrees(np.arcsin(normal[2]));azim=np.degrees(np.arctan2(normal[1],normal[0]));ax.view_init(elev*.75+12,azim+18);ax.set_box_aspect([1,1,1]);ax.set_title(f'Open end {capid}',fontsize=9);ax.tick_params(labelsize=5)
   fig.tight_layout();fig.savefig(OUT/'预览'/(name+'_端口近景.png'),dpi=160);plt.close(fig)
  result={'models':records,'dataset':'Four regular branching geometries with paired full end-cap deletion','length_unit':'m','volume_unit':'m3','source':'New parametric geometry; no existing experimental files modified','software':{'numpy':np.__version__,'scipy':scipy.__version__,'trimesh':trimesh.__version__,'manifold3d':'3.5.4','open3d':o3d.__version__,'compiler':compiler},'segmentation_or_estimator_run':False}
  (OUT/'参数与参考体积'/'模型参数.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
  cols=['name','family','variant','open_ends','point_count','removed_point_count','reference_volume_m3','pcd_sha256','obj_sha256','blend_sha256']
  with (OUT/'参数与参考体积'/'数据清单.csv').open('x',encoding='utf-8-sig',newline='') as file:
   writer=csv.DictWriter(file,cols);writer.writeheader();writer.writerows([{k:r[k] for k in cols} for r in records])
  (OUT/'参数与参考体积'/'各模型体积.txt').write_text('\n'.join(f"{r['name']}\t{r['reference_volume_m3']:.5f} m³" for r in records)+'\n',encoding='utf-8')
  (OUT/'参数与参考体积'/'验证记录.json').write_text(json.dumps({'all_passed':True,'variant_count':12,'blender_reloaded_count':12,'checks':'OBJ and BLEND exact vertex/face readback; PCD binary/Open3D exact XYZ/RGB; finite/unique closed samples; cap interior removal; mandatory rim preservation; mesh/point bounds identical; connected manifold with expected boundary loops; volume convergence','segmentation_or_estimator_run':False},ensure_ascii=False,indent=2),encoding='utf-8')
  (OUT/'README.md').write_text('''# 规则多分支端盖开口 v1

模型目录12组OBJ/BLEND；点云目录12个二进制XYZ+RGB PCD。Y形、十字交叉型、树状、主根型各含闭合、单端开口、全部末端开口。所有数据单位为米，表面零壁厚，无内壳。

完整闭合实体由圆柱管段布尔并集形成，交汇处无重叠内部面；内部起点沿管轴向父管延长0.5倍本管半径，以形成稳定交叠，不改变外露端平面。512/1024圆周分辨率进行体积收敛检查，若不满足0.01%则继续加密。最终经float32规范化的闭合网格体积为参考，不提供虚构的并集解析体积。

开口版仅删除指定圆盘端盖，侧壁、端口圆周、管长均不变。全部末端开口包括基部，分别3/4/5/6个端口。闭合与开口共享顶点和原始点索引，颜色纯色不变。面积加权固定种子采样后按0.003 m体素选实际表面点，另保留全部共享端圈顶点，因此0.003 m不是等距/最小间距，也不保证最终每体素仅一个点。NPZ保存采样来源面、端盖标签和删除索引，端圈来源标签-2为补充圆周顶点，-1为采样器保留的网格顶点。

同类三个版本的reference_volume_m3严格相同，表示原完整实体的目标体积，不代表开口曲面本身具有唯一体积。DeepSeek请使用参数与参考体积/模型参数.json中的双精度值；TXT仅显示5位小数。不要把开放OBJ的有符号体积当真值。

生成脚本目录包含完整Python、C++与Blender后台脚本及中间网格NPZ。复现需要Python numpy/scipy/trimesh/manifold3d/open3d/matplotlib、MSVC和Blender；修改OUT后运行generate_regular_branches.py。禁止覆盖同名数据。Blender日志与回读验证保存在参数目录。未运行分割或待评价的体积估计程序，原实验未修改。
''',encoding='utf-8')
  for name in ['generate_regular_branches.py','regular_branch_blender.py','resample_003m.py','voxel_surface_sampler.cpp']:shutil.copy2(HERE/name,OUT/'生成脚本'/name)
  print('ALL_COMPLETE',len(records),'variants',sum(r['point_count'] for r in records),'points',flush=True)

if __name__=='__main__':main()
