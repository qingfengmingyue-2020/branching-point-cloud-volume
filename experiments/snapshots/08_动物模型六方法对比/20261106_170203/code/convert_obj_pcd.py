import os, sys, json, math, time, shutil
import numpy as np
SOURCE=r'E:\多分支点云\Blender生成的模型'
DEST=r'E:\多分支点云\Blender模型转成的pcd彩色点云及对应的体积文件'
STEP=.001
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
def read_obj(path):
    vertices=[];colors=[];faces=[]
    with open(path,encoding='utf-8-sig') as f:
        for line in f:
            if line.startswith('v '):
                a=line.split();vertices.append(tuple(map(float,a[1:4])))
                colors.append(tuple(map(float,a[4:7])) if len(a)>=7 else (.7,.72,.75))
            elif line.startswith('f '):
                ids=[int(a.split('/')[0]) for a in line.split()[1:]]
                ids=[i-1 if i>0 else len(vertices)+i for i in ids]
                faces.extend((ids[0],ids[j],ids[j+1]) for j in range(1,len(ids)-1))
    v=np.asarray(vertices,dtype=np.float64);c=np.clip(np.asarray(colors),0,1);t=np.asarray(faces,dtype=np.int32)
    assert len(v) and len(t) and t.min()>=0 and t.max()<len(v)
    return v,c,t
def stats(v,t):
    area=0.;vol=0.
    center=v.mean(axis=0)
    for start in range(0,len(t),100000):
        p=v[t[start:start+100000]];a,b,c=p[:,0]-center,p[:,1]-center,p[:,2]-center
        cross=np.cross(b-a,c-a)
        area+=float(np.linalg.norm(cross,axis=1).sum()*.5)
        vol+=float(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6)
    return area,abs(vol)
def audit():
    for fn in sorted(os.listdir(SOURCE)):
        if fn.lower().endswith('.obj'):
            v,c,t=read_obj(os.path.join(SOURCE,fn));a,vol=stats(v,t)
            print(json.dumps({'name':fn,'vertices':len(v),'triangles':len(t),'extent_m':np.ptp(v,axis=0).tolist(),'area_m2':a,'volume_m3':vol,'rough_points_million':a/STEP**2/1e6},ensure_ascii=False),flush=True)
def convert(fn):
    started=time.time();v,c,t=read_obj(os.path.join(SOURCE,fn));area,volume=stats(v,t)
    # A sealed material boundary is required for a meaningful signed mesh volume.
    edges=np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]));edges.sort(axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    assert np.all(counts==2),f'{fn}: mesh is not closed'
    del edges,counts
    temp=os.path.join(DEST,'_sampling_tmp_'+os.path.splitext(fn)[0]);os.makedirs(temp,exist_ok=True)
    # Dominant-axis triangle rasterization creates actual surface samples.
    # Oversample at 0.7 mm, then retain one surface point in each 1 mm 3D voxel.
    raster=STEP*.7
    handles={};candidates=0
    def spill(points,colors):
        nonlocal candidates
        if not len(points):return
        candidates+=len(points)
        points=points.astype(np.float32)
        buckets=np.floor(points[:,0].astype(np.float64)/STEP).astype(np.int32)//100
        order=np.argsort(buckets);buckets=buckets[order];points=points[order];colors=colors[order]
        starts=np.r_[0,np.flatnonzero(np.diff(buckets))+1,len(points)]
        for left,right in zip(starts[:-1],starts[1:]):
            bucket=int(buckets[left])
            if bucket not in handles:handles[bucket]=open(os.path.join(temp,str(bucket)+'.bin'),'wb')
            rec=np.empty(right-left,dtype=DT)
            for axis in range(3):rec[('x','y','z')[axis]]=points[left:right,axis]
            rgb=np.rint(np.clip(colors[left:right],0,1)*255).astype(np.uint32)
            rec['rgb']=(rgb[:,0]<<16)|(rgb[:,1]<<8)|rgb[:,2]
            rec.tofile(handles[bucket])
    for start in range(0,len(t),256):
        ids=t[start:start+256];p=v[ids];color=c[ids]
        normal=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);dominant=np.abs(normal).argmax(axis=1)
        for axis in range(3):
            sel=np.flatnonzero(dominant==axis)
            if not len(sel):continue
            other=[j for j in range(3) if j!=axis];q=p[sel][:,:,other]
            low=np.ceil(q.min(axis=1)/raster-.5).astype(np.int64)
            high=np.floor(q.max(axis=1)/raster-.5).astype(np.int64)
            size=np.maximum(high-low+1,0);nx,ny=size[:,0],size[:,1]
            n=nx*ny
            for k in range(len(sel)):
                if n[k]>2000000:raise RuntimeError('Unexpectedly large triangle')
            if n.max(initial=0)==0:continue
            # Flatten variable-size per-triangle grids into one vectorized batch.
            tri=np.repeat(np.arange(len(sel)),n)
            offsets=np.arange(int(n.sum()))-np.repeat(np.cumsum(n)-n,n)
            safe_ny=np.maximum(ny[tri],1)
            uv=(low[tri]+np.column_stack((offsets//safe_ny,offsets%safe_ny))+.5)*raster
            a=q[:,0];e1=q[:,1]-a;e2=q[:,2]-a
            det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
            valid=np.abs(det[tri])>1e-20
            d=uv-a[tri];den=np.where(valid,det[tri],1)
            u=(d[:,0]*e2[tri,1]-d[:,1]*e2[tri,0])/den
            w=(e1[tri,0]*d[:,1]-e1[tri,1]*d[:,0])/den
            keep=valid&(u>=-1e-9)&(w>=-1e-9)&(u+w<=1+1e-9)
            ix=sel[tri[keep]];u=u[keep,None];w=w[keep,None]
            pts=p[ix,0]+u*(p[ix,1]-p[ix,0])+w*(p[ix,2]-p[ix,0])
            rgb=color[ix,0]+u*(color[ix,1]-color[ix,0])+w*(color[ix,2]-color[ix,0])
            spill(pts,rgb)
        if start and start%102400==0:print('RASTER',fn,round(start/len(t)*100),'%',flush=True)
    # Vertices preserve very small tips and projected triangle boundary features.
    spill(v,c)
    for f in handles.values():f.close()
    output=os.path.join(DEST,os.path.splitext(fn)[0]+'.pcd')
    # Fixed-width POINTS/WIDTH slots let us stream the binary payload once.
    header=('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH {n:020d}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n:020d}\nDATA binary\n')
    total=0
    with open(output+'.partial','wb') as f:
        f.write(header.format(n=0).encode('ascii'))
        for bucket in sorted(handles):
            records=np.fromfile(os.path.join(temp,str(bucket)+'.bin'),dtype=DT)
            xyz=np.column_stack((records['x'],records['y'],records['z'])).astype(np.float64)
            keys=np.floor(xyz/STEP).astype(np.int32)
            # Boundary roundoff is handled globally by the same integer voxel key.
            _,idx=np.unique(keys,axis=0,return_index=True)
            records[idx].tofile(f);total+=len(idx)
            del records,xyz,keys,idx
            os.remove(os.path.join(temp,str(bucket)+'.bin'))
        f.seek(0);f.write(header.format(n=total).encode('ascii'))
    assert os.path.getsize(output+'.partial')==len(header.format(n=total).encode('ascii'))+16*total
    os.replace(output+'.partial',output);os.rmdir(temp)
    result={'name':os.path.splitext(fn)[0],'volume_m3':volume,'area_m2':area,'points':total,'sampling_voxel_m':STEP,'seconds':round(time.time()-started,1)}
    print('DONE '+json.dumps(result,ensure_ascii=False),flush=True)
    return result
if __name__=='__main__':
    if '--audit' in sys.argv:audit();sys.exit()
    os.makedirs(DEST,exist_ok=True)
    results=[]
    for fn in sorted(os.listdir(SOURCE)):
        if fn.lower().endswith('.obj'):
            results.append(convert(fn))
            with open(os.path.join(DEST,'_conversion_progress.json'),'w',encoding='utf-8') as f:json.dump(results,f,ensure_ascii=False,indent=2)
    with open(os.path.join(DEST,'各模型体积.txt'),'w',encoding='utf-8-sig') as f:
        for r in results:f.write(f"{r['name']}\t{r['volume_m3']:.12f} m³\n")
    os.remove(os.path.join(DEST,'_conversion_progress.json'))
    print('ALL_DONE',len(results),sum(r['points'] for r in results),flush=True)
