"""Build one closed, single-surface reference model in background Blender."""
import bpy,bmesh,math,json,hashlib,shutil
from pathlib import Path
from mathutils import Vector,Quaternion

OUT=Path(r'E:\多分支点云\Blender生成的模型')
NAME='五分支仿生实体_平面端盖_零壁厚封闭'
SUP=OUT/(NAME+'_建模资料')
assert not (OUT/(NAME+'.blend')).exists() and (not SUP.exists() or not any(SUP.iterdir())),'Output name conflict'
if (OUT/(NAME+'.obj')).exists():
 assert (OUT/(NAME+'.obj')).read_text(encoding='utf-8').startswith('# Units: meter; closed single outer surface; face IDs in companion JSON are zero-based'),'Unrecognized existing OBJ'
SUP.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.;scene.unit_settings.length_unit='METERS'

def ell(p,r):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=40,ring_count=24,location=p)
 ob=bpy.context.object;ob.scale=r;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)

def bez(p0,p1,p2,p3,t):return (1-t)**3*Vector(p0)+3*t*(1-t)**2*Vector(p1)+3*t*t*(1-t)*Vector(p2)+t**3*Vector(p3)
paths=[]
ell((0,0,1.17),(.76,.38,.43))
# Four gently swept, splayed legs. Extend below cut plane to create flat caps.
for x in [-1,1]:
 for y in [-1,1]:
  control=[(.48*x,.25*y,1.07),(.55*x,.31*y,.78),(.91*x,.48*y,.40),(1.04*x,.49*y,-.15)]
  paths.append({'name':f'leg_x{x:+d}_y{y:+d}','control_points_before_scaling_m':control})
  for i in range(33):
   t=i/32;p=bez(*control,t);r=.205*(1-t)+.145*t;ell(p,(r,r,r))
control=[(-.50,0,1.40),(-.88,0,1.48),(-1.02,0,1.77),(-1.06,0,2.20)]
paths.append({'name':'neck','control_points_before_scaling_m':control})
for i in range(34):
 t=i/33;r=.23*(1-t)+.168*t;ell(bez(*control,t),(r,r,r))
bpy.ops.object.select_all(action='SELECT');bpy.context.view_layer.objects.active=bpy.context.selected_objects[0];bpy.ops.object.join()
o=bpy.context.object;o.name=NAME;bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
mod=o.modifiers.new('Applied outer-surface union','REMESH');mod.mode='VOXEL';mod.voxel_size=.008;mod.use_smooth_shade=True;bpy.ops.object.modifier_apply(modifier=mod.name)
mod=o.modifiers.new('Applied junction smoothing','SMOOTH');mod.factor=.7;mod.iterations=8;bpy.ops.object.modifier_apply(modifier=mod.name)
bm=bmesh.new();bm.from_mesh(o.data)
for z,normal in [(0,(0,0,-1)),(2,(0,0,1))]:
 bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),plane_co=(0,0,z),plane_no=normal,clear_outer=True,dist=1e-7)
 edges=[e for e in bm.edges if e.is_boundary and all(abs(v.co.z-z)<1e-5 for v in e.verts)]
 assert edges
 bmesh.ops.holes_fill(bm,edges=edges,sides=0)
bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
lo=Vector(tuple(min(v.co[k] for v in bm.verts) for k in range(3)));hi=Vector(tuple(max(v.co[k] for v in bm.verts) for k in range(3)))
scale=Vector((2.4/(hi.x-lo.x),1.2/(hi.y-lo.y),2.0/(hi.z-lo.z)))
for v in bm.verts:v.co=Vector(((v.co.x-(lo.x+hi.x)/2)*scale.x,(v.co.y-(lo.y+hi.y)/2)*scale.y,(v.co.z-lo.z)*scale.z))
caplayer=bm.faces.layers.int.new('port_id');caps={i:[] for i in range(1,6)}
for f in bm.faces:
 f[caplayer]=0
 if all(abs(v.co.z-2)<1e-5 for v in f.verts):f[caplayer]=5
 elif all(abs(v.co.z)<1e-5 for v in f.verts):
  c=f.calc_center_median();f[caplayer]=1+(2 if c.x>0 else 0)+(1 if c.y>0 else 0)
 if f[caplayer]:caps[f[caplayer]].append(f)
assert all(len(v)>0 for v in caps.values())
bmesh.ops.triangulate(bm,faces=list(bm.faces));bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
assert all(f.calc_area()>1e-12 for f in bm.faces)
bm.verts.ensure_lookup_table();seen=set();todo=[bm.verts[0]]
while todo:
 v=todo.pop()
 if v in seen:continue
 seen.add(v);todo.extend(e.other_vert(v) for e in v.link_edges)
assert len(seen)==len(bm.verts)
volume=bm.calc_volume(signed=True);assert volume>0
bm.to_mesh(o.data);bm.free();o.data.update()
mat=bpy.data.materials.new('Light gray matte');mat.diffuse_color=(.64,.67,.70,1);mat.use_nodes=True
mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.64,.67,.70,1);mat.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.72
o.data.materials.append(mat)
ports={i:[] for i in range(1,6)}
attr=o.data.attributes['port_id']
for f in o.data.polygons:
 pid=attr.data[f.index].value;f.use_smooth=pid==0
 if pid:ports[pid].append(f.index)
for pid,faces in ports.items():
 group=o.vertex_groups.new(name=f'Port_{pid:02d}_cap_vertices')
 group.add(sorted({v for i in faces for v in o.data.polygons[i].vertices}),1.,'REPLACE')
o['wall_thickness_m']=0.;o['closed_reference_volume_m3']=volume;o['removable_planar_caps']=5
o['geometry_description']='One closed connected outer surface, no inner shell. Five face-tagged planar terminal caps.'
o['reference_image_note']='Approximate design interpretation, not exact inverse reconstruction of inconsistent views.'
objpath=OUT/(NAME+'.obj')
with objpath.open('w',encoding='utf-8',newline='\n') as f:
 f.write('# Units: meter; closed single outer surface; face IDs in companion JSON are zero-based\no FiveBranchReference\n')
 for v in o.data.vertices:f.write('v %.9g %.9g %.9g\n'%tuple(v.co))
 for face in o.data.polygons:f.write('f '+' '.join(str(i+1) for i in face.vertices)+'\n')
portinfo=[]
for pid,fs in ports.items():
 ids=sorted({v for i in fs for v in o.data.polygons[i].vertices});points=[o.data.vertices[i].co for i in ids]
 center=sum(points,Vector())/len(points)
 area=sum(o.data.polygons[i].area for i in fs)
 portinfo.append({'port_id':pid,'name':'neck' if pid==5 else f'leg_{pid}','face_indices_zero_based':fs,'vertex_indices_zero_based':ids,'plane_z_m':2 if pid==5 else 0,'centroid_m':list(center),'area_m2':area})

# Native viewport and camera previews, without opening a desktop window.
bpy.ops.object.camera_add();cam=bpy.context.object;cam.name='PreviewCamera';scene.camera=cam
scene.render.engine='BLENDER_WORKBENCH';scene.display.shading.light='STUDIO';scene.display.shading.color_type='MATERIAL'
scene.display.shading.show_shadows=True;scene.display.shading.show_cavity=True;scene.display.shading.cavity_type='BOTH'
scene.display.shading.background_type='WORLD';scene.world=bpy.data.worlds.new('White background');scene.world.color=(1,1,1)
scene.render.resolution_x=1100;scene.render.resolution_y=1000;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.film_transparent=False
views=[('Perspective',(-4.2,-5.5,3.5)),('Front',(-6,0,1.1)),('Side',(0,-6,1.1)),('Top',(0,0,7))]
target=Vector((0,0,1.0))
for name,pos in views:
 cam.location=pos;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=3.05
 scene.render.filepath=str(SUP/(name+'.png'));bpy.ops.render.render(write_still=True)
cam.location=views[0][1];cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
for screen in bpy.data.screens:
 for area in screen.areas:
  if area.type=='VIEW_3D':
   area.spaces.active.shading.color_type='MATERIAL';reg=area.spaces.active.region_3d;reg.view_location=(0,0,1);reg.view_distance=4.5;reg.view_rotation=Quaternion((.854,.354,.146,.354)).normalized()
bpy.context.preferences.filepaths.save_version=0
blendpath=OUT/(NAME+'.blend');bpy.ops.wm.save_as_mainfile(filepath=str(blendpath),compress=True)
parameters={'name':NAME,'units':'m','dimensions_m':[2.4,1.2,2.0],'wall_thickness_m':0,'closed':True,'mesh_volume_m3':volume,'vertices':len(o.data.vertices),'triangles':len(o.data.polygons),'voxel_union_width_before_scaling_m':.008,'design_paths':paths,'post_union_affine_scale':list(scale),'pre_scale_bbox_min':list(lo),'pre_scale_bbox_max':list(hi),'ports':portinfo,'blender_version':bpy.app.version_string,'validation':{'single_connected_component':True,'closed_manifold_consistently_oriented':True,'positive_triangle_areas':True,'positive_signed_volume':True},'source_image':r'C:\Users\DELL\AppData\Local\Temp\codex-clipboard-0d21f672-a50f-4fe4-bbbe-318adefcc17c.png','notes':['Design image interpreted approximately; prioritize 2.4 x 1.2 x 2.0 m overall dimensions.','Surface only, no internal shell; model encloses finite volume.','Only closed geometry generated; no PCD or open version yet.','Mesh volume is a discrete mesh reference, not an analytic truth or tested volume estimate.']}
for p in [blendpath,objpath]:parameters[p.suffix[1:]+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
(SUP/'模型参数与端盖索引.json').write_text(json.dumps(parameters,ensure_ascii=False,indent=2),encoding='utf-8')
(SUP/'参考体积.txt').write_text(f'Closed mesh reference volume: {volume:.5f} m³\nFull precision: {volume!r} m³\n',encoding='utf-8')
shutil.copy2(__file__,SUP/Path(__file__).name)
bpy.ops.wm.open_mainfile(filepath=str(blendpath),load_ui=False)
meshobs=[x for x in bpy.context.scene.objects if x.type=='MESH'];assert len(meshobs)==1
assert abs(meshobs[0]['closed_reference_volume_m3']-volume)<1e-12
assert 'port_id' in meshobs[0].data.attributes
print('MODEL_COMPLETE',json.dumps({'blend':str(blendpath),'obj':str(objpath),'volume_m3':volume,'ports':5},ensure_ascii=False),flush=True)
