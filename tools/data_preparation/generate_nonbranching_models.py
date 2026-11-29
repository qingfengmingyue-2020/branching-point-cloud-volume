"""Generate and verify eight closed analytical model meshes and surface-only PCDs.

No segmentation or experimental volume-estimation pipeline is imported or run.
OBJ mesh volume is the numerical reference; analytical volume checks discretization.
Existing deliverables are never overwritten. Blender runs in background mode.
"""
from pathlib import Path
import sys,json,math,csv,hashlib,subprocess,tempfile,shutil,time,platform,gc
import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(r'E:\非分叉结构点云')
MODELS=ROOT/'模型';CLOUDS=ROOT/'点云'
BLENDER=Path(r'C:\Users\DELL\AppData\Local\Programs\Blender\blender-5.2.2-windows-x64\blender.exe')
VOXEL=0.005
COLOR=np.array([184,194,204],dtype=np.uint8)
SEED=20261031
VOLUME_REL_TOL=1e-4
HERE=Path(__file__).resolve().parent
IO=HERE/'blender_nonbranching_io.py'

SPECS=[
 {'name':'01_球体_零壁厚封闭','english':'Sphere','kind':'sphere','parameters':{'radius_m':.6},'formula':'4*pi*r^3/3','analytic':4*math.pi*.6**3/3},
 {'name':'02_椭球体_零壁厚封闭','english':'Ellipsoid','kind':'ellipsoid','parameters':{'semi_axes_m':[.9,.6,.4]},'formula':'4*pi*a*b*c/3','analytic':4*math.pi*.9*.6*.4/3},
 {'name':'03_圆柱体_零壁厚封闭','english':'Cylinder','kind':'cylinder','parameters':{'radius_m':.4,'height_m':1.8},'formula':'pi*r^2*h','analytic':math.pi*.4**2*1.8},
 {'name':'04_圆台体_零壁厚封闭','english':'Conical frustum','kind':'frustum','parameters':{'bottom_radius_m':.55,'top_radius_m':.25,'height_m':1.6},'formula':'pi*h*(R^2+R*r+r^2)/3','analytic':math.pi*1.6*(.55**2+.55*.25+.25**2)/3},
 {'name':'05_弯曲管状实体_零壁厚封闭','english':'Capped circular bend','kind':'bend','parameters':{'centerline_radius_m':1.,'cross_section_radius_m':.22,'bend_angle_deg':120.,'centerline_plane':'XZ','endpoint_caps':'planar disks normal to endpoint tangents'},'formula':'pi*r^2*R*theta; theta in radians','analytic':math.pi*.22**2*(2*math.pi/3)},
 {'name':'06_正方体_零壁厚封闭','english':'Cube','kind':'cube','parameters':{'edge_length_m':1.},'formula':'L^3','analytic':1.},
 {'name':'07_圆锥体_零壁厚封闭','english':'Cone','kind':'cone','parameters':{'bottom_radius_m':.55,'height_m':1.8,'tip_radius_m':0.},'formula':'pi*r^2*h/3','analytic':math.pi*.55**2*1.8/3},
 {'name':'08_单叶双曲面体_零壁厚封闭','english':'Capped one sheet hyperboloid','kind':'hyperboloid','parameters':{'a_m':.35,'c_m':.7,'local_z_min_m':-.8,'local_z_max_m':.8,'equation_before_translation':'x^2/a^2 + y^2/a^2 - z^2/c^2 = 1','endpoint_caps':'planar disks'},'formula':'2*pi*a^2*(H + H^3/(3*c^2))','analytic':2*math.pi*.35**2*(.8+.8**3/(3*.7**2))},
]

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as stream:
  for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def triangulate_rings(rings,cap_start=False,cap_end=False):
 verts=[];indices=[];faces=[]
 for ring in rings:
  ring=np.asarray(ring);ids=np.arange(len(verts),len(verts)+len(ring));indices.append(ids);verts.extend(ring.tolist())
 for lower,upper in zip(indices,indices[1:]):
  n=max(len(lower),len(upper))
  for j in range(n):
   k=(j+1)%n
   if len(lower)==1:faces.append([lower[0],upper[k],upper[j]])
   elif len(upper)==1:faces.append([lower[j],lower[k],upper[0]])
   else:faces.extend([[lower[j],lower[k],upper[k]],[lower[j],upper[k],upper[j]]])
 for endpoint,flip in [(indices[0],True),(indices[-1],False)]:
  needed=cap_start if flip else cap_end
  if not needed:continue
  center=np.mean(np.array(verts)[endpoint],axis=0);c=len(verts);verts.append(center.tolist())
  for j in range(len(endpoint)):
   k=(j+1)%len(endpoint)
   faces.append([c,endpoint[k],endpoint[j]] if flip else [c,endpoint[j],endpoint[k]])
 return np.asarray(verts,dtype=float),np.asarray(faces,dtype=np.int64)

def geometry(spec,factor=1):
 k=spec['kind'];nt=512*factor;nz=256*factor;t=2*math.pi*np.arange(nt)/nt
 if k in ['sphere','ellipsoid']:
  radii=np.array([.6,.6,.6]) if k=='sphere' else np.array([.9,.6,.4])
  rings=[]
  for j,phi in enumerate(np.linspace(-math.pi/2,math.pi/2,nz+1)):
   if j in [0,nz]:ring=np.array([[0,0,math.sin(phi)]])*radii
   else:ring=np.column_stack([np.cos(phi)*np.cos(t),np.cos(phi)*np.sin(t),np.full(nt,np.sin(phi))])*radii
   rings.append(ring)
  v,f=triangulate_rings(rings)
 elif k in ['cylinder','frustum','cone','hyperboloid']:
  if k=='hyperboloid':z=np.linspace(-.8,.8,nz+1);r=.35*np.sqrt(1+(z/.7)**2)
  elif k=='cylinder':z=np.array([0,1.8]);r=np.array([.4,.4])
  elif k=='frustum':z=np.array([0,1.6]);r=np.array([.55,.25])
  else:z=np.array([0,1.8]);r=np.array([.55,0.])
  rings=[np.array([[0,0,zz]]) if rr==0 else np.column_stack([rr*np.cos(t),rr*np.sin(t),np.full(nt,zz)]) for rr,zz in zip(r,z)]
  v,f=triangulate_rings(rings,True,k!='cone')
 elif k=='bend':
  rings=[]
  for u in np.linspace(-math.pi/3,math.pi/3,nz+1):
   radial=1+.22*np.cos(t)
   rings.append(np.column_stack([radial*np.cos(u),.22*np.sin(t),radial*np.sin(u)]))
  v,f=triangulate_rings(rings,True,True)
 else:
  mesh=trimesh.creation.box(extents=[1,1,1]);v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces)
 # Match the coordinates Blender actually stores before any reference calculation.
 shift=np.array([0,0,-v[:,2].min()]);v=(v+shift).astype(np.float32).astype(np.float64)
 mesh=trimesh.Trimesh(vertices=v,faces=f,process=False)
 if mesh.volume<0:mesh.invert()
 assert mesh.is_winding_consistent and mesh.is_watertight
 return mesh,shift,{'azimuth_segments':nt if k!='cube' else None,'profile_intervals':nz if k in ['sphere','ellipsoid','hyperboloid','bend'] else None,'refinement_factor':factor}

def mesh_checks(mesh,spec):
 edges=np.sort(np.asarray(mesh.edges),axis=1);_,counts=np.unique(edges,axis=0,return_counts=True)
 v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces)
 g=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr()
 ncomponents=connected_components(g,directed=False)[0]
 assert ncomponents==1 and np.all(counts==2) and mesh.euler_number==2
 assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0
 assert np.all(mesh.area_faces>1e-15) and np.isfinite(v).all()
 assert abs(v[:,2].min())<1e-7 and len(np.unique(v,axis=0))==len(v)
 expected_dimensions={
  'sphere':[1.2,1.2,1.2],'ellipsoid':[1.8,1.2,.8],
  'cylinder':[.8,.8,1.8],'frustum':[1.1,1.1,1.6],
  'bend':[1.22-.78*math.cos(math.pi/3),.44,2*1.22*math.sin(math.pi/3)],
  'cube':[1.,1.,1.],'cone':[1.1,1.1,1.8],
  'hyperboloid':[2*.35*math.sqrt(1+(.8/.7)**2)]*2+[1.6]
 }[spec['kind']]
 assert np.allclose(mesh.extents,expected_dimensions,rtol=0,atol=3e-7)
 # The generated surfaces admit a direct nonintersection argument: monotone-z
 # positive-radius ring profiles (single poles allowed), cube, or embedded bend.
 proof='Surface of revolution or elliptical scaling with monotone z, positive interior radius, noncrossing caps and a nonoverlapping ordered triangulation.'
 if spec['kind']=='cube':proof='Six faces of a convex unit cube with disjoint interiors.'
 if spec['kind']=='bend':
  assert 1.>.22 and 2*1*math.sin(math.pi/3)>2*.22
  proof='Circular tube with minor radius 0.22 < centerline radius 1, angle 120 < 180 degrees; endpoint center separation exceeds two minor radii. Ordered disjoint ring strips and endpoint disks form an embedded capped bend.'
 return {'watertight':True,'consistent_winding':True,'surface_components':ncomponents,'edge_incidence_min':int(counts.min()),'edge_incidence_max':int(counts.max()),'euler_characteristic':int(mesh.euler_number),'minimum_triangle_area_m2':float(mesh.area_faces.min()),'unique_vertices':True,'expected_dimensions_m':expected_dimensions,'dimensions_match':True,'dimension_tolerance_m':3e-7,'self_intersection_check':'constructive geometric argument, not a general triangle-pair intersection solver','self_intersection_basis':proof}

def keep_representatives(points,ids,origin,dims):
 grid=np.floor((points-origin)/VOXEL).astype(np.int64)
 assert (grid>=0).all() and (grid<dims).all()
 keys=grid[:,0]+dims[0]*(grid[:,1]+dims[1]*grid[:,2])
 dist=np.sum((points-(origin+(grid+.5)*VOXEL))**2,axis=1)
 order=np.lexsort((dist,keys));_,first=np.unique(keys[order],return_index=True);chosen=order[first]
 return points[chosen],ids[chosen]

def surface_sample(mesh,seed):
 rng=np.random.default_rng(seed);v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces)
 origin=np.floor(mesh.bounds[0]/VOXEL)*VOXEL-VOXEL
 dims=np.ceil((mesh.bounds[1]-origin)/VOXEL).astype(np.int64)+3
 points,ids=keep_representatives(v,np.full(len(v),-1,np.int64),origin,dims)
 total=int(math.ceil(20*mesh.area/VOXEL**2));cdf=np.cumsum(mesh.area_faces);cdf/=cdf[-1]
 for start in range(0,total,250000):
  n=min(250000,total-start)
  face=np.searchsorted(cdf,rng.random(n));s=np.sqrt(rng.random(n));t=rng.random(n)
  tri=v[f[face]];q=tri[:,0]*(1-s[:,None])+tri[:,1]*(s*(1-t))[:,None]+tri[:,2]*(s*t)[:,None]
  points,ids=keep_representatives(np.vstack([points,q]),np.r_[ids,face],origin,dims)
 points=points.astype(np.float32)
 assert len(np.unique(points,axis=0))==len(points) and np.isfinite(points).all()
 return points,ids,{'method':'Area-weighted independent triangle samples plus mesh vertices; one actual surface sample nearest each occupied voxel center','voxel_width_m':VOXEL,'grid_origin_m':origin.tolist(),'random_seed':seed,'random_candidate_count':total,'mesh_vertex_candidates':len(v),'candidate_density_per_area_voxel':20,'strict_equal_spacing':False,'interior_points_generated':False}

def write_pcd(path,points):
 dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')]);a=np.empty(len(points),dtype=dtype)
 for j,k in enumerate(['x','y','z']):a[k]=points[:,j]
 a['rgb']=(int(COLOR[0])<<16)|(int(COLOR[1])<<8)|int(COLOR[2])
 h=f'# .PCD v0.7 - Surface only, coordinates in metres\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(a)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n'
 with path.open('wb') as stream:stream.write(h.encode('ascii'));a.tofile(stream)

def cap_coverage(points,spec,shift):
 q=points.astype(float)-shift;kind=spec['kind'];counts={}
 if kind in ['cylinder','frustum','hyperboloid','cone']:
  if kind=='hyperboloid':levels=[('lower_cap',-.8),('upper_cap',.8)]
  elif kind=='cone':levels=[('base_cap',0.)]
  else:levels=[('lower_cap',0.),('upper_cap',spec['parameters']['height_m'])]
  for name,z in levels:
   radius=spec['parameters'].get('radius_m',spec['parameters'].get('bottom_radius_m',.35*np.sqrt(1+(z/.7)**2)))
   if name=='upper_cap' and kind=='frustum':radius=.25
   counts[name+'_interior_points']=int(np.sum((np.abs(q[:,2]-z)<2e-7)&(np.linalg.norm(q[:,:2],axis=1)<.8*radius)))
 elif kind=='bend':
  for name,u in [('start',-math.pi/3),('end',math.pi/3)]:
   center=np.array([math.cos(u),0,math.sin(u)]);normal=np.array([-math.sin(u),0,math.cos(u)])
   d=q-center;s=d@normal;rad=np.linalg.norm(d-s[:,None]*normal,axis=1)
   counts[name+'_cap_interior_points']=int(np.sum((np.abs(s)<2e-7)&(rad<.8*.22)))
 elif kind=='cube':
  for axis in range(3):
   for side in [-.5,.5]:
    others=[a for a in range(3) if a!=axis]
    counts[f'axis_{axis}_side_{side}_interior_points']=int(np.sum((np.abs(q[:,axis]-side)<2e-7)&np.all(np.abs(q[:,others])<.4,axis=1)))
 if counts:assert min(counts.values())>100
 return {'checked_planar_face_interiors':counts,'all_present':True,'plane_tolerance_m':2e-7}

def point_triangle_distance(p,tri):
 # Scale-independent plane projection and barycentric containment. In particular,
 # no absolute area cutoff is used for the small triangles near ellipsoid poles.
 a,b,c=tri[:,0],tri[:,1],tri[:,2];u=b-a;v=c-a;w=p-a
 normal=np.cross(u,v);normal2=np.einsum('ij,ij->i',normal,normal)
 signed=np.einsum('ij,ij->i',w,normal)
 projection=p-normal*(signed/normal2)[:,None]
 wp=projection-a;uu=np.einsum('ij,ij->i',u,u);uv=np.einsum('ij,ij->i',u,v);vv=np.einsum('ij,ij->i',v,v)
 wu=np.einsum('ij,ij->i',wp,u);wv=np.einsum('ij,ij->i',wp,v);den=uu*vv-uv*uv
 beta=(wu*vv-wv*uv)/den;gamma=(wv*uu-wu*uv)/den
 inside=(beta>=0)&(gamma>=0)&(beta+gamma<=1)
 distance=np.abs(signed)/np.sqrt(normal2)
 edges=[]
 for start,end in [(a,b),(b,c),(c,a)]:
  delta=end-start;t=np.clip(np.einsum('ij,ij->i',p-start,delta)/np.einsum('ij,ij->i',delta,delta),0,1)
  edges.append(np.linalg.norm(p-start-t[:,None]*delta,axis=1))
 return np.where(inside,distance,np.min(edges,axis=0))

def cloud_checks(path,points,mesh,seed,source_faces):
 # Binary header reader is independent of Open3D and verifies packed RGB bits.
 with path.open('rb') as stream:
  header={}
  while True:
   words=stream.readline().decode('ascii').split()
   if words:header[words[0]]=words[1:]
   if words and words[0]=='DATA':break
  data=np.fromfile(stream,dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
 xyz=np.column_stack([data[k] for k in ['x','y','z']])
 assert np.array_equal(xyz,points) and len(data)==int(header['POINTS'][0])
 packed=(int(COLOR[0])<<16)|(int(COLOR[1])<<8)|int(COLOR[2]);assert np.all(data['rgb']==packed)
 # Open3D legacy Windows I/O may not support Unicode paths: copy only for reading.
 with tempfile.TemporaryDirectory(prefix='pcd_verify_') as td:
  local=Path(td)/'cloud.pcd';shutil.copyfile(path,local);cloud=o3d.io.read_point_cloud(str(local))
  assert len(cloud.points)==len(points)
  assert np.array_equal(np.asarray(cloud.points),points.astype(float))
  assert np.allclose(np.asarray(cloud.colors),COLOR/255,rtol=0,atol=1e-12)
 distances=cKDTree(points).query(points,k=2,workers=-1)[0][:,1]
 rng=np.random.default_rng(seed+1000);ix=rng.choice(len(points),min(1024,len(points)),replace=False)
 faces=source_faces[ix];dist=np.empty(len(ix));on_face=faces>=0
 dist[on_face]=point_triangle_distance(points[ix[on_face]],mesh.triangles[faces[on_face]])
 if np.any(~on_face):dist[~on_face]=cKDTree(mesh.vertices).query(points[ix[~on_face]])[0]
 assert np.isfinite(dist).all() and dist.max()<5e-7
 quantiles={str(q):float(np.quantile(distances,q)) for q in [0,.01,.05,.25,.5,.75,.95,.99,1]}
 return {'binary_readback_exact':True,'open3d_readback_exact':True,'rgb_readback_exact':True,'nonfinite_points':0,'duplicate_points':0,'sampled_point_to_mesh_count':len(ix),'point_to_mesh_method':'Independent scale-free barycentric triangle-distance calculation on retained source faces; nearest mesh vertex for vertex candidates','max_sampled_distance_to_mesh_m':float(dist.max()),'surface_distance_tolerance_m':5e-7,'nearest_neighbor_distance_m':quantiles}

def main():
 MODELS.mkdir(parents=True,exist_ok=True);CLOUDS.mkdir(parents=True,exist_ok=True)
 outputs=[MODELS/(s['name']+ext) for s in SPECS for ext in ['.obj','.blend']]+[CLOUDS/(s['name']+'.pcd') for s in SPECS]
 outputs += [CLOUDS/n for n in ['模型参数.json','数据清单.csv','各模型体积.txt','解析体积与网格体积.csv','验证记录.json','README.md','generate_nonbranching_models.py','blender_nonbranching_io.py']]
 conflicts=[str(p) for p in outputs if p.exists()]
 resume='--resume-created' in sys.argv
 if conflicts and (not resume or any(Path(p).suffix not in ['.obj','.blend','.pcd'] for p in conflicts)):
  raise FileExistsError('Will not overwrite existing deliverables: '+json.dumps(conflicts,ensure_ascii=False))
 assert BLENDER.exists() and IO.exists()
 started=time.time();records=[];jobs=[]
 with tempfile.TemporaryDirectory(prefix='nonbranching_mesh_') as tmp:
  tmp=Path(tmp)
  for i,spec in enumerate(SPECS,1):
   for factor in [1,2,4]:
    mesh,shift,res=geometry(spec,factor)
    rel=abs(mesh.volume-spec['analytic'])/spec['analytic']
    if rel<=VOLUME_REL_TOL:break
    del mesh;gc.collect()
   else:raise RuntimeError('Discretization tolerance not met: '+spec['name'])
   tests=mesh_checks(mesh,spec)
   print('MESH_READY',spec['name'],len(mesh.vertices),len(mesh.faces),rel,flush=True)
   path=tmp/f'mesh_{i}.npz';np.savez(path,vertices=mesh.vertices,faces=mesh.faces)
   jobs.append({'name':spec['name'],'kind':spec['kind'],'mesh_npz':str(path),'obj_path':str(MODELS/(spec['name']+'.obj')),'blend_path':str(MODELS/(spec['name']+'.blend')),'analytic_volume_m3':spec['analytic'],'validation_output':str(tmp/'blender_validation.json'),'reuse_existing':resume and (MODELS/(spec['name']+'.blend')).exists()})
   records.append({**spec,'analytic_volume_m3':spec['analytic'],'units':{'length':'m','area':'m2','volume':'m3'},'surface_wall_thickness_m':0.,'translation_m':shift.tolist(),'resolution':res,'initial_mesh_relative_volume_error':rel,'mesh_checks':tests})
   del mesh;gc.collect()
  manifest=tmp/'manifest.json';manifest.write_text(json.dumps(jobs,ensure_ascii=False),encoding='utf-8')
  result=subprocess.run([str(BLENDER),'--background','--factory-startup','--python',str(IO),'--',str(manifest)],capture_output=True,text=True,encoding='utf-8',errors='replace')
  print(result.stdout[-6000:],flush=True)
  if result.returncode or not (tmp/'blender_validation.json').exists():raise RuntimeError(result.stderr+'\n'+result.stdout[-4000:])
  blender_checks=json.loads((tmp/'blender_validation.json').read_text(encoding='utf-8'))
  previews=[]
  for i,(spec,record,bc) in enumerate(zip(SPECS,records,blender_checks),1):
   obj=MODELS/(spec['name']+'.obj');blend=MODELS/(spec['name']+'.blend');pcd=CLOUDS/(spec['name']+'.pcd')
   mesh=trimesh.load_mesh(obj,process=False,maintain_order=True)
   assert isinstance(mesh,trimesh.Trimesh)
   check=mesh_checks(mesh,spec);relative=abs(mesh.volume-spec['analytic'])/spec['analytic']
   assert relative<=VOLUME_REL_TOL
   with np.load(tmp/f'mesh_{i}.npz') as expect:
    assert np.array_equal(mesh.faces,expect['faces'])
    coordinate_error=float(np.max(np.abs(mesh.vertices-expect['vertices'])));assert coordinate_error<=5.1e-10
   assert len(mesh.vertices)==bc['vertices'] and len(mesh.faces)==bc['triangles']
   print('SAMPLING',spec['name'],flush=True)
   points,face_ids,sampling=surface_sample(mesh,SEED+i)
   if not pcd.exists():write_pcd(pcd,points)
   cloud_validation=cloud_checks(pcd,points,mesh,SEED+i,face_ids)
   cloud_validation['planar_surface_coverage']=cap_coverage(points,spec,np.asarray(record['translation_m']))
   record.update({'reference_volume_m3':float(mesh.volume),'reference_basis':'Signed divergence-theorem volume of the actual exported OBJ mesh sampled by the PCD generator','mesh_analytic_relative_difference':float((mesh.volume-spec['analytic'])/spec['analytic']),'mesh_analytic_absolute_relative_difference_pct':relative*100,'surface_area_m2':float(mesh.area),'bounds_m':mesh.bounds.tolist(),'dimensions_m':mesh.extents.tolist(),'mesh_vertices':len(mesh.vertices),'mesh_triangles':len(mesh.faces),'point_count':len(points),'rgb_uint8':COLOR.tolist(),'sampling':sampling,'mesh_checks':check,'obj_readback':{'single_mesh':True,'faces_identical':True,'maximum_coordinate_serialization_error_m':coordinate_error},'blend_readback':bc,'cloud_checks':cloud_validation,'files':{ext:{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for ext,p in [('obj',obj),('blend',blend),('pcd',pcd)]}})
   record.pop('analytic',None)
   previews.append((spec['english'],points[np.linspace(0,len(points)-1,min(6500,len(points)),dtype=int)]))
   print('DONE',spec['name'],'points',len(points),'mesh_V',mesh.volume,'NN_median',cloud_validation['nearest_neighbor_distance_m']['0.5'],flush=True)
   del mesh,points,face_ids;gc.collect()
  meta={'dataset':'Eight nonbranching closed surface analytical models','generated_at':'2026-10-31','length_unit':'m','color':'neutral light grey','models':records,'generation':{'python_version':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'trimesh':trimesh.__version__,'open3d':o3d.__version__,'blender':blender_checks[0]['blender_version'],'base_seed':SEED,'mesh_analytic_relative_tolerance':VOLUME_REL_TOL,'segmentation_pipeline_executed':False,'measurement_estimator_executed':False,'elapsed_seconds':time.time()-started}}
  (CLOUDS/'模型参数.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
  validation={'all_passed':True,'models':[{'name':r['name'],'mesh':r['mesh_checks'],'obj':r['obj_readback'],'blend':r['blend_readback'],'pcd':r['cloud_checks'],'mesh_analytic_absolute_relative_difference_pct':r['mesh_analytic_absolute_relative_difference_pct']} for r in records],'note':'Self-intersection was excluded by the constructive geometry of these specific shapes, not a general triangle-pair intersection search. Shape previews are an additional visual check. All geometry checks operate on actual exported mesh coordinates.'}
  (CLOUDS/'验证记录.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
  for filename,columns in [('数据清单.csv',['name','english','point_count','reference_volume_m3','analytic_volume_m3','mesh_analytic_absolute_relative_difference_pct','mesh_vertices','mesh_triangles']),('解析体积与网格体积.csv',['name','analytic_volume_m3','reference_volume_m3','mesh_analytic_relative_difference','mesh_analytic_absolute_relative_difference_pct'])]:
   with (CLOUDS/filename).open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows([{k:r[k] for k in columns} for r in records])
  (CLOUDS/'各模型体积.txt').write_text('\n'.join(r['name']+'\t'+f"{r['reference_volume_m3']:.5f} m³" for r in records)+'\n',encoding='utf-8')
  (CLOUDS/'README.md').write_text('''# 非分叉结构封闭表面点云

单位为米。模型表面零壁厚、无内壳，但封闭外表面围成非零实体体积。模型文件仅包含OBJ与BLEND；点云为二进制XYZ+RGB PCD，不含内部填充点。

直接参考值是实际导出OBJ的有符号网格体积，不是某个待评价切片算法的输出；解析体积用于验证几何离散化，二者相对偏差不超过0.01%。JSON与CSV保留双精度，TXT显示5位小数。它们不是物理实测真值。

名义采样宽度0.005 m。按三角形面积随机采样并加入网格顶点，在固定体素格中选离体素中心最近的实际表面样本。不是精确等距点阵，也不保证任意两点距离至少0.005 m。模型参数中记录实际最近邻距离分位数。封口面也参与采样。

所有尺寸、公式、局部定义、底部Z=0的平移、网格分辨率、随机种子、软件版本与文件哈希见模型参数.json。单叶双曲面方程使用平移前的局部Z；弯管是圆弧中心线、恒定圆截面、两端平面封闭的实体，不是空心管壳。

生成程序使用本机Blender后台运行，不打开窗口。复现需要numpy、scipy、trimesh、rtree、open3d、matplotlib以及Blender。修改脚本顶部ROOT可输出到新的空目录；遇同名文件立即停止，绝不清空已有目录。blender_nonbranching_io.py须与generate_nonbranching_models.py同目录。

验收包括拓扑流形、封闭性、法向朝向、连通性、退化面、体积偏差、OBJ/BLEND重新读取、PCD二进制及Open3D重新读取、RGB、重复点和近邻统计。自交依据特定参数化构造的几何性质排除，未宣称运行通用三角形两两相交求解器。额外对每个点云抽取1024点核验到实际网格的距离。

未运行分割或论文待评价的体积计算算法，未修改现有多分支数据和论文。
''',encoding='utf-8')
  # Internal QA image kept outside the deliverable model/point-cloud folders.
  fig=plt.figure(figsize=(15,8))
  for i,(label,q) in enumerate(previews,1):
   ax=fig.add_subplot(2,4,i,projection='3d');ax.scatter(*q.T,s=.65,color=COLOR/255,depthshade=True)
   ax.set_title(label,fontsize=10);ax.set_box_aspect(np.maximum(np.ptp(q,axis=0),.1));ax.view_init(23,-60);ax.set_xlabel('X / m',fontsize=7);ax.set_ylabel('Y / m',fontsize=7);ax.set_zlabel('Z / m',fontsize=7);ax.tick_params(labelsize=6)
  fig.tight_layout()
  preview=HERE/'nonbranching_preview.png';fig.savefig(preview,dpi=180);plt.close(fig)
 shutil.copy2(__file__,CLOUDS/'generate_nonbranching_models.py')
 shutil.copy2(IO,CLOUDS/'blender_nonbranching_io.py')
 print('ALL_COMPLETE',len(records),'elapsed',time.time()-started,'preview',preview,flush=True)

if __name__=='__main__':main()
