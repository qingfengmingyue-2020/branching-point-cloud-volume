import bpy, os, math, bmesh
from mathutils import Vector
base=os.path.dirname(os.path.abspath(__file__))
out=os.path.join(base,'树状分支_OBJ_BLEND');os.makedirs(out,exist_ok=True)
name='树状多级分支体_零壁厚封闭'
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
parts=[]
def limb(coords,radii):
    # Spherical joints blend the tapered segments into a continuous tree.
    for co,r in zip(coords,radii):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,radius=r,location=co);parts.append(bpy.context.object)
    for i in range(len(coords)-1):
        a,b=Vector(coords[i]),Vector(coords[i+1]);d=b-a
        bpy.ops.mesh.primitive_cone_add(vertices=24,radius1=radii[i],radius2=radii[i+1],depth=d.length,location=(a+b)/2)
        p=bpy.context.object;p.rotation_euler=d.to_track_quat('Z','Y').to_euler();parts.append(p)
limb([(0,0,0),(0,0,1),(.05,0,1.8),(.4,0,2.6),(1.3,0,3.35),(2.3,0,4.2),(3.25,.05,5.05)],[.31,.29,.26,.24,.20,.14,.045])
limb([(.03,0,1.4),(-.8,0,1.95),(-1.7,0,2.4),(-2.7,0,2.8),(-3.5,0,3.05)],[.25,.21,.16,.10,.035])
limb([(.4,0,2.6),(.05,0,3.5),(-.45,0,4.25),(-.6,0,4.95),(-.42,0,5.7)],[.23,.19,.14,.09,.035])
limb([(-.45,0,4.25),(-1.25,0,4.35),(-2.1,0,4.7)],[.13,.09,.028])
limb([(1.3,0,3.35),(2.15,0,3.4),(3.0,0,3.5),(3.6,0,3.65)],[.18,.13,.08,.025])
limb([(-1.7,0,2.4),(-1.9,.02,3.1),(-1.8,.02,3.55)],[.14,.09,.025])
limb([(-2.7,0,2.8),(-2.8,0,3.35),(-2.95,0,3.65)],[.10,.065,.022])
limb([(-.8,0,1.95),(-1.65,-.1,1.8),(-2.2,-.1,1.6)],[.15,.08,.025])
limb([(2.3,0,4.2),(2.35,.03,4.85),(2.55,.03,5.45)],[.12,.08,.025])
limb([(1.3,0,3.35),(1.25,.03,4.0),(1.15,.03,4.4)],[.12,.07,.022])
limb([(.05,0,3.5),(-.65,.1,3.8),(-1.2,.1,3.7)],[.13,.075,.022])
# Short tertiary twigs create the irregular antler-like silhouette in the image.
twigs=[((-.6,0,4.95),(-1.05,.02,5.25)),((-.6,0,4.95),(-.95,-.03,5.55)),((-.42,0,5.5),(-.22,.04,5.68)),((-1.25,0,4.35),(-1.55,.02,4.8)),((-1.75,0,4.55),(-2.25,0,4.5)),((-2.05,0,4.68),(-2.25,.04,4.95)),((-1.85,0,3.3),(-2.15,0,3.55)),((-1.9,0,3.1),(-1.65,0,3.35)),((-2.85,0,3.45),(-2.65,0,3.7)),((-3.05,0,2.9),(-3.55,.04,2.7)),((-1.65,-.1,1.8),(-1.95,-.1,2.05)),((2.15,0,3.4),(2.85,.05,3.9)),((3.0,0,3.5),(3.5,-.03,3.4)),((3.25,.05,5.05),(3.65,.05,5.45)),((2.85,.02,4.7),(3.6,0,4.85)),((2.35,0,4.85),(2.2,0,5.25)),((1.25,0,4.0),(1.5,0,4.25)),((1.2,0,4.2),(.98,0,4.48)),((3.15,.05,4.98),(3.7,.05,5.12))]
for a,b in twigs:limb([a,b],[.06,.018])
bpy.ops.object.select_all(action='SELECT');bpy.context.view_layer.objects.active=parts[0];bpy.ops.object.join();obj=bpy.context.object;obj.name=name
mod=obj.modifiers.new('Unified branch surface','REMESH');mod.mode='VOXEL';mod.voxel_size=.014;mod.use_smooth_shade=True;bpy.ops.object.modifier_apply(modifier=mod.name)
mod=obj.modifiers.new('Smooth junctions','SMOOTH');mod.factor=.6;mod.iterations=4;bpy.ops.object.modifier_apply(modifier=mod.name)
m=obj.data;bm=bmesh.new();bm.from_mesh(m);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
bad=sum(not e.is_manifold for e in bm.edges);assert bad==0
chi=len(bm.verts)-len(bm.edges)+len(bm.faces);assert chi==2
vol=bm.calc_volume(signed=False);bm.to_mesh(m);bm.free()
for p in m.polygons:p.use_smooth=True
mat=bpy.data.materials.new('Reference red');mat.diffuse_color=(.65,.045,.035,1);m.materials.append(mat)
obj['wall_thickness']=0.;obj['description']='Single closed outer surface; no inner wall; all branch tips and trunk base capped';obj['reference_volume_cubic_units']=vol
m.calc_loop_triangles()
with open(os.path.join(out,name+'.obj'),'w',encoding='ascii',newline='\n') as f:
    f.write('# Closed tree outer surface; zero wall thickness; embedded RGB\no BranchedTree\n')
    for v in m.vertices:f.write('v %.9g %.9g %.9g 0.80 0.12 0.10\n'%tuple(v.co))
    for v in m.vertices:f.write('vn %.9g %.9g %.9g\n'%tuple(v.normal))
    f.write('s 1\n')
    for t in m.loop_triangles:f.write('f '+' '.join(f'{i+1}//{i+1}' for i in t.vertices)+'\n')
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d;reg.view_rotation=Vector((0,-1,.10)).to_track_quat('Z','Y');reg.view_distance=11;reg.view_location=(0,0,2.8)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out,name+'.blend'))
print('CHECK non_manifold_edges=',bad,'Euler=',chi,'enclosed_volume=',vol,flush=True)
