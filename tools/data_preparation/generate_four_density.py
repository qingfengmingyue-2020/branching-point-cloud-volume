from pathlib import Path
import numpy as np,json,subprocess,struct,hashlib,csv,time,shutil,tempfile
from scipy.spatial import cKDTree
OUT=Path(r'E:\论文实验\非分支闭合点云');SRC=Path(r'E:\非分叉结构点云\模型');META=json.loads(Path(r'E:\非分叉结构点云\点云\模型参数.json').read_text(encoding='utf-8'))
CASES=[('圆柱','03_','#409bdd'),('圆锥','07_','#ee795c'),('弯管','05_','#35ad7a'),('单叶双曲面体','08_','#6375cf')];HS=[.001,.003,.005,.007,.009]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def obj(p):
 v=[];f=[]
 for l in p.read_text(encoding='utf-8').splitlines():
  s=l.split()
  if s and s[0]=='v':v.append(list(map(float,s[1:4])))
  if s and s[0]=='f':
   ix=[int(t.split('/')[0])-1 for t in s[1:]]
   for i in range(1,len(ix)-1):f.append([ix[0],ix[i],ix[i+1]])
 return np.asarray(v,dtype='<f8'),np.asarray(f,dtype='<i4')
def main():
 for name,_,_ in CASES:
  for h in HS:
   if (OUT/f'{name}{h:.3f}.pcd').exists():raise FileExistsError(name+str(h))
 records=[];start=time.time()
 work=Path(tempfile.mkdtemp(prefix='paper_density_'))
 cpp=Path(r'E:\非分叉结构点云\点云0.003m\voxel_surface_sampler.cpp');shutil.copy2(cpp,work/cpp.name)
 install=subprocess.check_output([r'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe','-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip()
 bat=work/'build.bat';bat.write_text('@echo off\ncall "'+install+'\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\ncl /nologo /O2 /std:c++17 /EHsc voxel_surface_sampler.cpp /Fe:sample.exe\n',encoding='ascii')
 subprocess.run(['cmd','/d','/c',str(bat)],cwd=work,check=True)
 rawdtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('face','<i4')]);dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
 provenance=OUT/'采样来源';provenance.mkdir(exist_ok=True)
 for case,(name,prefix,col) in enumerate(CASES):
  src=next(SRC.glob(prefix+'*.obj'));before=sha(src);v,f=obj(src);old=next(m for m in META['models'] if m['name'].startswith(prefix))
  tri=v[f];volume=float(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6)
  assert abs(volume-old['reference_volume_m3'])<1e-8
  for h in HS:
   seed=2026110600+case;stem=f'{name}{h:.3f}';print('START',stem,flush=True)
   inp=work/'mesh.bin';rawfile=work/'raw.bin'
   with inp.open('wb') as file:
    file.write(struct.pack('<QQdQ',len(v),len(f),h,seed));v.tofile(file);f.tofile(file)
   subprocess.run([str(work/'sample.exe'),str(inp),str(rawfile)],check=True)
   with rawfile.open('rb') as file:head=struct.unpack('<8sQ3d3QQd',file.read(80))
   n=head[1];raw=np.memmap(rawfile,dtype=rawdtype,mode='r',offset=80,shape=(n,));final=OUT/(stem+'.pcd')
   rgb=int(col[1:],16)
   header=f'# Surface points, metres, source scale 1; nominal voxel {h}\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n'.encode('ascii')
   part=OUT/(stem+'.partial')
   with part.open('xb') as file:
    file.write(header)
    for begin in range(0,n,250000):
     a=raw[begin:begin+250000];b=np.empty(len(a),dtype=dtype)
     for k in 'xyz':b[k]=a[k]
     b['rgb']=rgb;b.tofile(file)
   saved=np.memmap(part,dtype=dtype,mode='r',offset=len(header),shape=(n,));points=np.column_stack([saved[k] for k in 'xyz'])
   assert np.isfinite(points).all() and np.all(saved['rgb']==rgb)
   assert all(np.array_equal(saved[k],raw[k]) for k in 'xyz')
   assert len(np.unique(points.view('V12').ravel()))==n
   rng=np.random.default_rng(seed);ix=rng.choice(n,min(n,10000),replace=False)
   tree=cKDTree(points);near=tree.query(points[ix],k=2,workers=4)[0][:,1];assert np.all(near>0)
   face=raw['face'][ix];valid=face>=0;t=v[f[face[valid]]];p=points[ix[valid]].astype(float);norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);distance=np.abs(np.einsum('ij,ij->i',p-t[:,0],norm))/np.linalg.norm(norm,axis=1);assert distance.max()<1e-6
   bounds=np.array([points.min(0),points.max(0)]);assert np.max(np.abs(bounds-np.array([v.min(0),v.max(0)])))<h
   facefile=provenance/(stem+'_来源面.npy');np.save(facefile,np.array(raw['face']))
   entry={'name':name,'file':final.name,'voxel_m':h,'seed':seed,'point_count':n,'color_hex':col,'scale':1,'source_obj':str(src),'source_sha256':before,'reference_volume_m3':volume,'analytic_volume_m3':old['analytic_volume_m3'],'geometry_parameters':old['parameters'],'translation_m':old['translation_m'],'bounds_m':bounds.tolist(),'nearest_distance_sample_quantiles_m':{str(q):float(np.quantile(near,q)) for q in [.01,.05,.5,.95,.99]},'nearest_query_count':len(ix),'maximum_sampled_source_face_plane_distance_m':float(distance.max()),'candidates':head[-2],'source_face_indices':str(facefile),'source_face_note':'-1 denotes an explicitly retained source mesh vertex; nonnegative indices refer to source OBJ triangulation order','finite':True,'duplicates':0,'rgb_readback_exact':True,'coordinates_readback_exact':True}
   del saved;raw._mmap.close();del raw,tree,points
   part.rename(final);entry['sha256']=sha(final);records.append(entry)
   save(OUT/'生成记录.json',{'complete':False,'models':records,'nominal_spacing_note':'Voxel width, not strict equal spacing or minimum point distance.'})
   print('DONE',stem,n,flush=True)
  assert sha(src)==before
 save(OUT/'生成记录.json',{'complete':True,'models':records,'source_scale_unchanged':True,'source_files_unchanged':True,'elapsed_seconds':time.time()-start,'nominal_spacing_note':'Voxel width, not strict equal spacing or minimum point distance. Samples are area-weighted surface candidates, choosing actual point nearest each occupied voxel center; no voxel centroids.'})
 with (OUT/'点云清单.csv').open('w',encoding='utf-8-sig',newline='') as file:
  writer=csv.DictWriter(file,fieldnames=['name','file','voxel_m','point_count','color_hex','reference_volume_m3','sha256']);writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in records)
 (OUT/'参考体积.txt').write_text('\n'.join(name+' '+format(next(r['reference_volume_m3'] for r in records if r['name']==name),'.10f')+' m3' for name,_,_ in CASES),encoding='utf-8')
 shutil.copy2(cpp,provenance/cpp.name);shutil.copy2(__file__,provenance/Path(__file__).name)
 print('ALL_COMPLETE',sum(r['point_count'] for r in records),flush=True)
if __name__=='__main__':main()
