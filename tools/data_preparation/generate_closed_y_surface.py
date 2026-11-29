import bpy, os, bmesh
from mathutils import Vector
base=os.path.dirname(os.path.abspath(__file__))
out=os.path.join(base,'Y形零壁厚_OBJ_BLEND');os.makedirs(out,exist_ok=True)
name='Y形分支体_零壁厚封闭'
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
parts=[]
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32,radius=.52)
parts.append(bpy.context.object)
for end in [(0,0,-1.8),(-1.65,0,2.35),(1.65,0,2.35)]:
    b=Vector(end);a=-b.normalized()*.15;d=b-a
    bpy.ops.mesh.primitive_cylinder_add(vertices=96,radius=.52,depth=d.length,location=(a+b)/2)
    p=bpy.context.object;p.rotation_euler=d.to_track_quat('Z','Y').to_euler();parts.append(p)
bpy.ops.object.select_all(action='SELECT');bpy.context.view_layer.objects.active=parts[0];bpy.ops.object.join();obj=bpy.context.object;obj.name=name
mod=obj.modifiers.new('Continuous Y junction','REMESH');mod.mode='VOXEL';mod.voxel_size=.014;mod.use_smooth_shade=True;bpy.ops.object.modifier_apply(modifier=mod.name)
mod=obj.modifiers.new('Smooth junction and cap rims','SMOOTH');mod.factor=.6;mod.iterations=5;bpy.ops.object.modifier_apply(modifier=mod.name)
m=obj.data;bm=bmesh.new();bm.from_mesh(m);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
bad=sum(not e.is_manifold for e in bm.edges);chi=len(bm.verts)-len(bm.edges)+len(bm.faces)
assert bad==0 and chi==2
volume=bm.calc_volume(signed=False);bm.to_mesh(m);bm.free()
for p in m.polygons:p.use_smooth=True
mat=bpy.data.materials.new('Reference red');mat.diffuse_color=(.65,.045,.035,1);m.materials.append(mat)
obj['wall_thickness']=0.;obj['open_ends']=0;obj['reference_volume_cubic_units']=volume
obj['description']='Closed Y-shaped single outer surface; three capped ends; no internal wall or cavity'
m.calc_loop_triangles()
with open(os.path.join(out,name+'.obj'),'w',encoding='ascii',newline='\n') as f:
    f.write('# Closed Y outer surface; zero wall thickness; embedded RGB\no ClosedYSurface\n')
    for v in m.vertices:f.write('v %.9g %.9g %.9g 0.80 0.12 0.10\n'%tuple(v.co))
    for v in m.vertices:f.write('vn %.9g %.9g %.9g\n'%tuple(v.normal))
    f.write('s 1\n')
    for t in m.loop_triangles:f.write('f '+' '.join(f'{i+1}//{i+1}' for i in t.vertices)+'\n')
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d;reg.view_rotation=Vector((.08,-1,.15)).to_track_quat('Z','Y');reg.view_distance=8;reg.view_location=(0,0,.25)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out,name+'.blend'))
print('CHECK non_manifold_edges=',bad,'Euler=',chi,'volume=',volume,flush=True)
