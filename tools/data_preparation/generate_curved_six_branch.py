"""Closed reference plus exact eight-cap deletion pair, native background Blender."""
import bpy,bmesh,math,json,hashlib,shutil,sys
from pathlib import Path
from mathutils import Vector,Quaternion

OUT=Path(r'E:\多分支点云\Blender生成的模型')
STEM='弯曲主干六侧枝实体'
CLOSED=STEM+'_平面端盖_零壁厚封闭';OPEN=STEM+'_零壁厚_全部末端开口'
SUP=OUT/(STEM+'_建模资料');STAGE=Path(__file__).resolve().parent/'six_branch_build_v2'
assert not SUP.exists() and all(not (OUT/(n+e)).exists() for n in [CLOSED,OPEN] for e in ['.blend','.obj']),'Output conflict'
STAGE.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.;scene.unit_settings.length_unit='METERS'
paths=[];cuts=[]

def bez(c,t):return sum((Vector(p)*w for p,w in zip(c,[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3])),Vector())
def trunk(z):
 t=z/2.4;return Vector((.06*math.sin(2*math.pi*t),.035*math.sin(2*math.pi*t+.4),z))
def tube(name,centers,radii):
 n=112;verts=[];faces=[];lastu=None
 for i,p in enumerate(centers):
  tangent=(centers[min(i+1,len(centers)-1)]-centers[max(0,i-1)]).normalized()
  if lastu is None:
   ref=Vector((0,1,0)) if abs(tangent.y)<.9 else Vector((1,0,0));u=tangent.cross(ref).normalized()
  else:u=(lastu-tangent*lastu.dot(tangent)).normalized()
  w=tangent.cross(u).normalized();lastu=u
  for j in range(n):
   a=2*math.pi*j/n;verts.append(p+radii[i]*(math.cos(a)*u+math.sin(a)*w))
 for i in range(len(centers)-1):
  for j in range(n):faces.append((i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j))
 faces.append(tuple(reversed(range(n))));faces.append(tuple((len(centers)-1)*n+j for j in range(n)))
 m=bpy.data.meshes.new(name);m.from_pydata(verts,[],faces);m.update();o=bpy.data.objects.new(name,m);scene.collection.objects.link(o)
 o.select_set(True);bpy.context.view_layer.objects.active=o
zs=[-.10+2.70*i/150 for i in range(151)]
tube('S curved trunk',[trunk(z) for z in zs],[.235-.045*max(0,min(1,z/2.4)) for z in zs])
cuts.extend([{'id':1,'name':'trunk_base','point':list(trunk(0)),'normal':[0,0,-1]},{'id':2,'name':'trunk_top','point':list(trunk(2.4)),'normal':[0,0,1]}])
for level,(z,angles,lengths,radii) in enumerate([(.53,[0,180],[.85,.82],[.125,.115]),(1.15,[60,240],[.83,.81],[.115,.105]),(1.80,[120,300],[.82,.85],[.105,.115])]):
 for j,(angle,length,r) in enumerate(zip(angles,lengths,radii)):
  d=Vector((math.cos(math.radians(angle)),math.sin(math.radians(angle)),0));start=trunk(z)
  end=start+d*length+Vector((0,0,.08+level*.035))
  control=[start,start+d*.30+Vector((0,0,.015)),end-d*.20-Vector((0,0,.08)),end]
  # Radial planes avoid clipping the distant trunk or other branch levels.
  normal=d.copy()
  centers=[bez(control,i/65) for i in range(66)]+[end+normal*.08]
  rr=[r*1.3+(r-r*1.3)*i/65 for i in range(66)]+[r]
  tube(f'branch_{level}_{j}',centers,rr)
  cuts.append({'id':len(cuts)+1,'name':f'level_{level+1}_branch_{j+1}','point':list(end),'normal':list(normal)})
  paths.append({'level':level+1,'azimuth_deg':angle,'control_points_before_scaling_m':[list(p) for p in control],'endpoint_radius_before_scaling_m':r})
bpy.ops.object.select_all(action='SELECT');bpy.context.view_layer.objects.active=bpy.context.selected_objects[0];bpy.ops.object.join()
o=bpy.context.object;o.name=CLOSED;bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
mod=o.modifiers.new('Applied smooth outer union','REMESH');mod.mode='VOXEL';mod.voxel_size=.008;mod.use_smooth_shade=True;bpy.ops.object.modifier_apply(modifier=mod.name)
mod=o.modifiers.new('Applied junction smoothing','SMOOTH');mod.factor=.65;mod.iterations=22;bpy.ops.object.modifier_apply(modifier=mod.name)
bm=bmesh.new();bm.from_mesh(o.data);layer=bm.faces.layers.int.new('port_id')
for cut in cuts:
 point=Vector(cut['point']);normal=Vector(cut['normal'])
 bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),plane_co=point,plane_no=normal,clear_outer=True,dist=1e-7)
 edges=[e for e in bm.edges if e.is_boundary];assert edges
 assert all(abs((v.co-point).dot(normal))<2e-5 for e in edges for v in e.verts),'Cut removed another cap'
 new=bmesh.ops.holes_fill(bm,edges=edges,sides=0)['faces'];assert len(new)==1,('Expected one cap',cut,len(new))
 # A center fan avoids long, near-collinear diagonals in the planar n-gon.
 # Preserve the boundary vertex order and project only the new center to its plane.
 for face in new:
  ring=list(face.verts);center=sum((v.co for v in ring),Vector())/len(ring)
  center-=normal*(center-point).dot(normal)
  cv=bm.verts.new(center);bm.faces.remove(face)
  for a,b in zip(ring,ring[1:]+ring[:1]):
   tri=bm.faces.new((a,b,cv));tri[layer]=cut['id']
bmesh.ops.triangulate(bm,faces=list(bm.faces));bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
lo=Vector(tuple(min(v.co[k] for v in bm.verts) for k in range(3)));hi=Vector(tuple(max(v.co[k] for v in bm.verts) for k in range(3)))
scale=Vector((2./(hi.x-lo.x),1.5/(hi.y-lo.y),2.4/(hi.z-lo.z)))
def transform(p):return Vector(((p[0]-(lo.x+hi.x)/2)*scale.x,(p[1]-(lo.y+hi.y)/2)*scale.y,(p[2]-lo.z)*scale.z))
for v in bm.verts:v.co=transform(v.co)
bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
assert all(f.calc_area()>1e-13 for f in bm.faces)
bm.verts.ensure_lookup_table();todo=[bm.verts[0]];seen=set()
while todo:
 v=todo.pop()
 if v in seen:continue
 seen.add(v);todo.extend(e.other_vert(v) for e in v.link_edges)
assert len(seen)==len(bm.verts)
volume=bm.calc_volume(signed=True);assert volume>0;bm.to_mesh(o.data);bm.free();o.data.update()
attr=o.data.attributes['port_id'];ports=[]
for cut in cuts:
 ids=[f.index for f in o.data.polygons if attr.data[f.index].value==cut['id']];assert ids
 verts=sorted({i for j in ids for i in o.data.polygons[j].vertices});area=sum(o.data.polygons[j].area for j in ids)
 normal=Vector([cut['normal'][k]/scale[k] for k in range(3)]).normalized();point=transform(cut['point'])
 assert max(abs((o.data.vertices[i].co-point).dot(normal)) for i in verts)<3e-6
 ports.append({'port_id':cut['id'],'name':cut['name'],'face_indices_zero_based':ids,'vertex_indices_zero_based':verts,'plane_point_m':list(point),'outward_normal':list(normal),'area_m2':area})
 group=o.vertex_groups.new(name=f"Port_{cut['id']:02d}_rim_and_cap");group.add(verts,1.,'REPLACE')
for f in o.data.polygons:f.use_smooth=attr.data[f.index].value==0
mat=bpy.data.materials.new('Light gray matte');mat.diffuse_color=(.68,.70,.73,1);o.data.materials.append(mat)
o['wall_thickness_m']=0.;o['closed_reference_volume_m3']=volume;o['planar_terminal_count']=8
o['description']='Single connected outer surface, no internal shell; reference-image interpretation, not exact inverse reconstruction.'

def objwrite(obj,path):
 with path.open('x',encoding='utf-8',newline='\n') as f:
  f.write('# Units: meters; single outer surface; no inner shell\no CurvedSixBranch\n')
  for v in obj.data.vertices:f.write('v %.9g %.9g %.9g\n'%tuple(v.co))
  for face in obj.data.polygons:f.write('f '+' '.join(str(i+1) for i in face.vertices)+'\n')
objwrite(o,STAGE/(CLOSED+'.obj'))
closedverts=[tuple(v.co) for v in o.data.vertices];closedfaces=[tuple(f.vertices) for f in o.data.polygons]
# Reuse identical vertices and noncap triangles: exact deletion pair.
keep=[i for i in range(len(closedfaces)) if attr.data[i].value==0]
mesh=bpy.data.meshes.new(OPEN);mesh.from_pydata(closedverts,[],[closedfaces[i] for i in keep]);mesh.update()
opened=bpy.data.objects.new(OPEN,mesh);scene.collection.objects.link(opened);opened.data.materials.append(mat)
for f in mesh.polygons:f.use_smooth=True
opened['wall_thickness_m']=0.;opened['target_complete_solid_volume_m3']=volume;opened['open_end_count']=8
opened['description']='Closed reference with exactly eight tagged planar caps removed; no additional inner wall.'
objwrite(opened,STAGE/(OPEN+'.obj'));opened.hide_render=True;opened.hide_set(True)

scene.render.engine='BLENDER_WORKBENCH';sh=scene.display.shading;sh.light='STUDIO';sh.color_type='MATERIAL';sh.show_shadows=True;sh.show_cavity=False
sh.background_type='WORLD';scene.world=bpy.data.worlds.new('White');scene.world.color=(1,1,1)
scene.render.resolution_x=1000;scene.render.resolution_y=1000;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
bpy.ops.object.camera_add();camera=bpy.context.object;scene.camera=camera;camera.name='PreviewCamera';camera.data.type='ORTHO';camera.data.ortho_scale=3.05
target=Vector((0,0,1.2));views=[('Perspective',(4,-6,3.7)),('Front',(0,-6,1.2)),('Side',(6,0,1.2)),('Top',(0,0,7))]
def setview(pos):camera.location=pos;camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
setview(views[0][1])
bpy.context.preferences.filepaths.save_version=0
def savevariant(obj,name):
 bpy.ops.object.select_all(action='DESELECT');obj.hide_set(False);obj.hide_render=False;obj.select_set(True);bpy.context.view_layer.objects.active=obj
 for screen in bpy.data.screens:
  for area in screen.areas:
   if area.type=='VIEW_3D':
    area.spaces.active.shading.color_type='MATERIAL';reg=area.spaces.active.region_3d;reg.view_location=(0,0,1.2);reg.view_distance=4.3;reg.view_rotation=Quaternion((.854,.354,.146,.354)).normalized()
 bpy.ops.wm.save_as_mainfile(filepath=str(STAGE/(name+'.blend')),compress=True)
# Save each file with only one mesh object.
scene.collection.objects.unlink(opened);savevariant(o,CLOSED);scene.collection.objects.link(opened);scene.collection.objects.unlink(o)
savevariant(opened,OPEN)
# Render the open model; orange boundary curves are preview-only, not saved meshes.
bm=bmesh.new();bm.from_mesh(opened.data);boundary=[e for e in bm.edges if e.is_boundary]
assert boundary and all(e.is_manifold or e.is_boundary for e in bm.edges)
assert all(sum(1 for e in v.link_edges if e.is_boundary)==2 for v in bm.verts if v.is_boundary)
remaining=set(boundary);loops=[]
while remaining:
 todo=[remaining.pop()];group=[]
 while todo:
  e=todo.pop();group.append(e)
  for v in e.verts:
   for other in v.link_edges:
    if other in remaining:remaining.remove(other);todo.append(other)
 loops.append(group)
assert len(loops)==8
orange=bpy.data.materials.new('Preview-only orange rim');orange.diffuse_color=(1,.35,.015,1)
curve=bpy.data.curves.new('PreviewOnlyRim','CURVE');curve.dimensions='3D';curve.bevel_depth=.002;curve.bevel_resolution=2
for e in boundary:
 s=curve.splines.new('POLY');s.points.add(1)
 for p,v in zip(s.points,e.verts):p.co=(*v.co,1)
rim=bpy.data.objects.new('Preview-only boundary highlight',curve);scene.collection.objects.link(rim);curve.materials.append(orange);bm.free()
for name,pos in views:
 setview(pos);scene.render.filepath=str(STAGE/(name+'.png'));bpy.ops.render.render(write_still=True)
records=[]
for name in [CLOSED,OPEN]:
 bpy.ops.wm.open_mainfile(filepath=str(STAGE/(name+'.blend')),load_ui=False)
 obs=[x for x in bpy.context.scene.objects if x.type=='MESH'];assert len(obs)==1
 actual=obs[0];assert len(actual.data.vertices)==len(closedverts)
 assert all(tuple(v.co)==closedverts[i] for i,v in enumerate(actual.data.vertices))
 assert len(actual.data.polygons)==(len(closedfaces) if name==CLOSED else len(keep))
 records.append({'name':name,'blend_reloaded':True,'mesh_objects':1,'vertices':len(actual.data.vertices),'triangles':len(actual.data.polygons),'modifiers':len(actual.modifiers)})
parameters={'name':STEM,'source_image':r'C:\Users\DELL\AppData\Local\Temp\codex-clipboard-0750ca05-85a7-4164-aee4-b79fbb479e88.png','units':'m','dimensions_m':[2.,1.5,2.4],'wall_thickness_m':0.,'closed_reference_volume_m3':volume,'source_mesh_vertices':len(closedverts),'source_mesh_triangles':len(closedfaces),'open_mesh_triangles':len(keep),'removed_cap_faces':len(closedfaces)-len(keep),'ports':ports,'open_face_to_closed_face_indices':keep,'paths_before_affine_scaling':paths,'affine_scale':list(scale),'affine_source_min':list(lo),'affine_source_max':list(hi),'voxel_union_width_m_before_scaling':.008,'blender_version':bpy.app.version_string,'checks':records,'closed_connected_manifold':True,'open_boundary_loops':8,'pair_exact_cap_deletion':True,'notes':['Image interpreted by coherent procedural geometry; not an exact inverse reconstruction.','Both variants share the closed reference volume. The open shell has no independently defined enclosed volume.','Boundary highlight curves are preview-only and excluded from saved model files.','No point clouds or evaluated volume-estimation algorithm generated/run.']}
for name in [CLOSED,OPEN]:
 parameters[name]={e:hashlib.sha256((STAGE/(name+e)).read_bytes()).hexdigest() for e in ['.blend','.obj']}
(STAGE/'模型参数与端盖索引.json').write_text(json.dumps(parameters,ensure_ascii=False,indent=2),encoding='utf-8')
(STAGE/'参考体积.txt').write_text(f'Complete closed reference mesh volume: {volume:.5f} m³\nFull precision: {volume!r} m³\nBoth variants target this same complete solid.\n',encoding='utf-8')
print('MODEL_PAIR_COMPLETE',json.dumps({'volume_m3':volume,'closed_triangles':len(closedfaces),'open_triangles':len(keep),'ports':8},ensure_ascii=False),flush=True)
