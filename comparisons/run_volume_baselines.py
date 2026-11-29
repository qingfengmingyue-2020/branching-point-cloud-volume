"""Run the preserved comparison worker on one input cloud (meters)."""
from pathlib import Path
import argparse, csv, os, shutil, tempfile
import numpy as np
from common import ROOT,load,program,save,sha

METHODS={'pca2d':'PCA_2D_convex','voxel':'Voxel_fill','convex3d':'Convex_3D','poisson':'Poisson_PCL','no_decomposition':'No_decomposition'}
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--methods',nargs='+',choices=METHODS,default=['pca2d','voxel','convex3d'])
    a.add_argument('--reference-volume',type=float)
    a.add_argument('--closed-bounds',type=Path,help='JSON [[xmin,ymin,zmin],[xmax,ymax,zmax]]; paired closed bounds for open-input voxel tests')
    a.add_argument('--poisson-exe',type=Path);a.add_argument('--pcl-bin',type=Path,nargs='*',default=[])
    args=a.parse_args()
    if not args.input.is_file():a.error('Input does not exist')
    if args.output.exists():a.error('Output must be a new directory')
    if args.reference_volume is not None and (not np.isfinite(args.reference_volume) or args.reference_volume<=0):a.error('Reference volume must be finite and positive')
    if 'poisson' in args.methods and (args.poisson_exe is None or not args.poisson_exe.is_file()):a.error('--poisson-exe is required')
    import json
    p=program();points=p.read_points(args.input)
    if len(points)<4 or not np.isfinite(points).all():a.error('Need at least four finite points')
    bounds=np.array(json.loads(args.closed_bounds.read_text(encoding='utf-8-sig'))) if args.closed_bounds else np.array([points.min(0),points.max(0)])
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):a.error('Invalid grid bounds')
    if np.any(points<bounds[0]-1e-7) or np.any(points>bounds[1]+1e-7):a.error('Grid bounds must contain every input point')
    shape=np.floor((bounds[1]-bounds[0])/.02).astype(int)+1
    if 'voxel' in args.methods and np.prod(shape,dtype=object)>100000000:a.error('Voxel grid exceeds 100 million cells')
    args.output.mkdir(parents=True)
    (args.output/'results').mkdir();(args.output/'code').mkdir()
    shutil.copy2(ROOT/'code/paper_algorithm.py',args.output/'code/program_v5_closure.py')
    os.environ['PATH']=os.pathsep.join([str(x.resolve()) for x in args.pcl_bin]+[os.environ.get('PATH','')])
    worker=load(Path(__file__).parent/'frozen/comparison_worker.py','preserved_worker')
    with tempfile.TemporaryDirectory(prefix='volume_baselines_') as temp:
        runtime=Path(temp);source=runtime/'source.pcd';shutil.copyfile(args.input,source)
        manifest={'runtime':str(runtime),'poisson_exe':str(args.poisson_exe.resolve()) if args.poisson_exe else None,
          'inputs':[{'name':args.input.stem,'path':str(source),'sha256':sha(source),'point_count':len(points),
                     'reference_volume_m3':args.reference_volume,'closed_bounds_m':bounds.tolist()}]}
        save(args.output/'manifest.json',manifest)
        save(args.output/'run_settings.json',{'input':str(args.input.resolve()),'input_sha256':sha(source),'grid_bounds_source':'paired_closed_bounds' if args.closed_bounds else 'input_bounds','grid_bounds':bounds,'voxel_m':.02,'slice_spacing_m':.02,'band_half_width_m':.005,'top_band_m':.01,'worker_sha256':sha(Path(worker.__file__))})
        rows=[]
        for name in dict.fromkeys(args.methods):
            method=METHODS[name];worker.worker(str(args.output),0,method)
            result=json.loads((args.output/'results'/('01_'+method)/'result.json').read_text(encoding='utf-8'));rows.append(result)
        save(args.output/'summary.json',{'complete':all(x['status']!='failed' for x in rows),'results':rows})
        if any(x['status']=='failed' for x in rows):raise RuntimeError('A baseline failed; inspect result.json and logs')
if __name__=='__main__':main()
