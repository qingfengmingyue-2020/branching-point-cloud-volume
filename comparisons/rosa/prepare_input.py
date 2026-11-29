from pathlib import Path
import argparse,os,sys
import numpy as np,open3d as o3d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import program,save,sha
def write_noff(points,normals,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,"w",encoding="ascii") as f:
        f.write("NOFF\n%d 0\n"%len(points))
        for p,n in zip(points,normals): f.write("%.9f %.9f %.9f %.9f %.9f %.9f\n"%tuple(list(p)+list(n)))

def build(path_out, points, voxel, cap, normal_radius):
    pcd=o3d.geometry.PointCloud(); pcd.points=o3d.utility.Vector3dVector(points)
    down=pcd.voxel_down_sample(voxel); dp=np.asarray(down.points,float)
    pre=len(dp)
    if pre>cap:
        idx=np.linspace(0,pre-1,cap).astype(int); dp=dp[idx]
    q=o3d.geometry.PointCloud(); q.points=o3d.utility.Vector3dVector(dp)
    q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius,max_nn=30))
    q.orient_normals_consistent_tangent_plane(20)
    n=np.asarray(q.normals,float)
    write_noff(dp,n,path_out)
    return dp,n,pre
def main():
    a=argparse.ArgumentParser(description='Preserved ROSA preprocessing; coordinates in meters')
    a.add_argument('--input',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--profile',choices=['shared','animal_initial'],default='shared');args=a.parse_args()
    if args.output.exists():a.error('Output must be a new directory')
    points=program().read_points(args.input)
    if len(points)<30 or not np.isfinite(points).all():a.error('Need at least 30 finite points')
    args.output.mkdir(parents=True)
    voxel,cap,radius=(.05,3500,.10) if args.profile=='shared' else (.06,1500,.12)
    dp,normals,pre=build(str(args.output/'case.off'),points,voxel,cap,radius)
    save(args.output/'preprocessing.json',{'input_sha256':sha(args.input),'profile':args.profile,'voxel_m':voxel,'cap_points':cap,'normal_radius_m':radius,'normal_max_nn':30,'orient_k':20,'pre_cap_count':pre,'output_count':len(dp),'finite_normals':bool(np.isfinite(normals).all())})
    import shutil
    shutil.copy2(Path(__file__).parent/'rosa_options.m',args.output/'case.m')
if __name__=='__main__':main()
