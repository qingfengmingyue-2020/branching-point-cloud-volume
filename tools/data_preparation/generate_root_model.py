import bpy, os, math, random, bmesh
from mathutils import Vector
base=os.path.dirname(os.path.abspath(__file__))
out=os.path.join(base,'主根型_OBJ_BLEND');os.makedirs(out,exist_ok=True)
name='主根型少量粗根分支体_零壁厚封闭'
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
parts=[]
def path(points,radii):
    for co,r in zip(points,radii):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=10,radius=r,location=co);parts.append(bpy.context.object)
    for a,b,r1,r2 in zip(points,points[1:],radii,radii[1:]):
        a,b=Vector(a),Vector(b);d=b-a
        bpy.ops.mesh.primitive_cone_add(vertices=24,radius1=r1,radius2=r2,depth=d.length,location=(a+b)/2)
        p=bpy.context.object;p.rotation_euler=d.to_track_quat('Z','Y').to_euler();parts.append(p)
# Main trunk has a flat capped top.
bpy.ops.mesh.primitive_cone_add(vertices=64,radius1=.38,radius2=.35,depth=1.5,location=(0,0,2.35));parts.append(bpy.context.object)
path([(0,0,1.75),(0,0,1.35),(.02,0,.65),(-.04,.03,-.1),(.03,.06,-.95),(.12,.05,-1.6)],[.37,.34,.23,.15,.075,.018])
random.seed(32)
for i in range(7):
    a=2*math.pi*i/7+.15
    radial=Vector((math.cos(a),math.sin(a),0));side=Vector((-math.sin(a),math.cos(a),0))
    scale=random.uniform(.85,1.10)
    p=[Vector((0,0,1.65)),radial*.35+Vector((0,0,1.05)),radial*(.95*scale)+Vector((0,0,.48)),radial*(1.55*scale)+side*.10+Vector((0,0,-.10)),radial*(2.1*scale)+side*.15+Vector((0,0,-.72)),radial*(2.45*scale)+side*.12+Vector((0,0,-1.1))]
    path(p,[.30,.25,.17,.105,.052,.014])
    for j in [2,3,4]:
        start=p[j]
        sign=1 if (i+j)%2 else -1
        direction=(radial*.45+side*sign*.48+Vector((0,0,-.9))).normalized()
        length=random.uniform(.65,1.05) if j<4 else .45
        q=[start,start+direction*length*.5,start+direction*length+radial*.10]
        radius=[.085,.06,.035][j-2]
        path(q,[radius,radius*.5,.011])
        if j<4:
            fork=q[1]+side*(-sign)*.25+Vector((0,0,-.35))
            path([q[1],fork,fork+Vector((0,0,-.23))],[radius*.45,.023,.009])
# A few short lateral roots on the downward central taproot.
for i in range(4):
    a=i*2.4;d=Vector((math.cos(a),math.sin(a),0))
    start=Vector((0,0,.45-i*.38))
    path([start,start+d*.27+Vector((0,0,-.28)),start+d*.44+Vector((0,0,-.65))],[.065-i*.009,.035,.01])
bpy.ops.object.select_all(action='SELECT');bpy.context.view_layer.objects.active=parts[0];bpy.ops.object.join();obj=bpy.context.object;obj.name=name
mod=obj.modifiers.new('Unified closed roots','REMESH');mod.mode='VOXEL';mod.voxel_size=.010;mod.use_smooth_shade=True;bpy.ops.object.modifier_apply(modifier=mod.name)
mod=obj.modifiers.new('Smooth root junctions','SMOOTH');mod.factor=.55;mod.iterations=4;bpy.ops.object.modifier_apply(modifier=mod.name)
m=obj.data;bm=bmesh.new();bm.from_mesh(m);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
bad=sum(not e.is_manifold for e in bm.edges);assert bad==0
# Count connected components; tiny tip fragments must not survive export.
unseen=set(bm.verts);components=[]
while unseen:
    todo=[unseen.pop()];comp=[]
    while todo:
        v=todo.pop();comp.append(v)
        for e in v.link_edges:
            w=e.other_vert(v)
            if w in unseen:unseen.remove(w);todo.append(w)
    components.append(comp)
assert len(components)==1, f'Unexpected disconnected roots: {len(components)}'
vol=bm.calc_volume(signed=False);bm.to_mesh(m);bm.free()
for p in m.polygons:p.use_smooth=True
mat=bpy.data.materials.new('Root gray brown');mat.diffuse_color=(.48,.45,.39,1);m.materials.append(mat)
obj['wall_thickness']=0.;obj['primary_lateral_roots']=7;obj['reference_volume_cubic_units']=vol
obj['description']='Taproot with seven coarse radial roots and tapered secondary roots; single closed outer surface; no inner wall'
m.calc_loop_triangles()
with open(os.path.join(out,name+'.obj'),'w',encoding='ascii',newline='\n') as f:
    f.write('# Closed taproot surface; zero wall thickness; embedded RGB\no CoarseTaproot\n')
    for v in m.vertices:f.write('v %.9g %.9g %.9g 0.62 0.59 0.53\n'%tuple(v.co))
    for v in m.vertices:f.write('vn %.9g %.9g %.9g\n'%tuple(v.normal))
    f.write('s 1\n')
    for t in m.loop_triangles:f.write('f '+' '.join(f'{i+1}//{i+1}' for i in t.vertices)+'\n')
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            reg=area.spaces.active.region_3d;reg.view_rotation=Vector((.3,-1,.15)).to_track_quat('Z','Y');reg.view_distance=9;reg.view_location=(0,0,.7)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out,name+'.blend'))
print('CHECK non_manifold_edges=',bad,'connected_components=',len(components),'volume=',vol,flush=True)
