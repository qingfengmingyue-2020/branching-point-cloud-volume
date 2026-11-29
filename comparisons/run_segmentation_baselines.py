"""LBC, LCCP, or ROSA graph-to-label adaptation followed by the shared volume estimator."""
from pathlib import Path
import argparse,csv,contextlib,math,subprocess,tempfile,shutil,time
import numpy as np
from common import program,save,sha
from graph_mapping import labels_from_graph

def read_graph(path):
    import networkx as nx
    vertices=[];edges=[]
    for line in path.read_text(encoding='ascii',errors='replace').splitlines():
        t=line.split()
        if not t:continue
        if t[0]=='v':vertices.append([float(x) for x in t[1:4]])
        elif t[0]=='e':edges.append((int(t[1])-1,int(t[2])-1))
    if not vertices or not np.isfinite(vertices).all():raise ValueError('Empty or invalid ROSA graph')
    g=nx.Graph()
    for i,pos in enumerate(vertices):g.add_node(i,pos=np.array(pos))
    if any(min(e)<0 or max(e)>=len(vertices) for e in edges):raise ValueError('Invalid graph edge')
    g.add_edges_from(edges);return g

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--method',choices=['lbc','lccp','rosa'],required=True)
    a.add_argument('--skeleton-cg',type=Path,help='ROSA CurveGraph output from MATLAB')
    a.add_argument('--segment-exe',type=Path,help='Compiled cpp/segment_tool.cpp for LCCP')
    a.add_argument('--pcl-bin',type=Path,nargs='*',default=[]);a.add_argument('--reference-volume',type=float)
    args=a.parse_args()
    if not args.input.is_file():a.error('Input does not exist')
    if args.output.exists():a.error('Output must be new')
    if args.reference_volume is not None and (not np.isfinite(args.reference_volume) or args.reference_volume<=0):a.error('Invalid reference volume')
    if args.method=='rosa' and (args.skeleton_cg is None or not args.skeleton_cg.is_file()):a.error('--skeleton-cg is required')
    if args.method=='lccp' and (args.segment_exe is None or not args.segment_exe.is_file()):a.error('--segment-exe is required')
    p=program();points=p.read_points(args.input)
    if len(points)<12 or not np.isfinite(points).all():a.error('Need at least 12 finite points')
    args.output.mkdir(parents=True);start=time.perf_counter();extra={}
    try:
        if args.method=='rosa':
            g=read_graph(args.skeleton_cg);labels,paths,pos=labels_from_graph(points,g,.01)
            extra={'skeleton_sha256':sha(args.skeleton_cg),'branches':len(paths),'matlab_skeleton_time_included':False}
            shutil.copy2(args.skeleton_cg,args.output/'skeleton.cg')
        elif args.method=='lbc':
            import open3d as o3d
            from pc_skeletor import LBC
            cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points));down=cloud.voxel_down_sample(.05)
            with (args.output/'lbc.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                model=LBC(point_cloud=down,down_sample=-1,debug=False,verbose=False);model.extract_skeleton();model.extract_topology()
            g=model.topology_graph;labels,paths,pos=labels_from_graph(points,g,.01)
            save(args.output/'skeleton_graph.json',{'nodes':[{'id':str(n),'pos':g.nodes[n]['pos']} for n in g.nodes],'edges':[[str(u),str(v)] for u,v in g.edges]})
            extra={'input_voxel_m':.05,'input_downsampled_points':len(down.points),'branches':len(paths),'contraction':'upstream defaults'}
        else:
            import os
            env=os.environ.copy();env['PATH']=os.pathsep.join([str(x.resolve()) for x in args.pcl_bin]+[env.get('PATH','')])
            with tempfile.TemporaryDirectory(prefix='lccp_') as temp:
                temp=Path(temp);source=temp/'input.pcd';shutil.copy2(args.input,source)
                command=[str(args.segment_exe.resolve()),str(source),'lccp',str(temp/'labels.bin'),str(temp/'summary.txt'),'.02','.10','.03','100']
                result=subprocess.run(command,env=env,capture_output=True,text=True,errors='replace',timeout=1800)
                (args.output/'lccp.log').write_text(result.stdout+result.stderr,encoding='utf-8')
                if result.returncode:raise RuntimeError('LCCP failed: '+str(result.returncode))
                labels=np.fromfile(temp/'labels.bin',dtype=np.int32).astype(np.int64)
                shutil.copy2(temp/'summary.txt',args.output/'lccp_summary.txt')
            extra={'voxel_m':.02,'seed_m':.10,'normal_radius_argument_m':.03,'min_segment_size':100,'tool_sha256':sha(args.segment_exe)}
        if labels.shape!=(len(points),) or np.any(labels<0):raise ValueError('Labels do not cover all original points')
        _,labels=np.unique(labels,return_inverse=True);np.savez_compressed(args.output/'labels.npz',labels=labels,original_indices=np.arange(len(points)))
        segmentation_seconds=time.perf_counter()-start;rows=[]
        for label in np.unique(labels):
            ids=np.flatnonzero(labels==label);res=p.calculate_part(points[ids]);folder=args.output/('part_%03d'%label);folder.mkdir()
            save(folder/'frame.json',res['transform'])
            with (folder/'sections.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(res['layers'][0]));w.writeheader();w.writerows(res['layers'])
            rows.append({'label':int(label),'points':len(ids),'volume_m3':float(res['volume_m3'])})
        volume=math.fsum(x['volume_m3'] for x in rows)
        save(args.output/'summary.json',{'complete':True,'method':args.method,'input_sha256':sha(args.input),'point_count':len(points),'parts':rows,'part_count':len(rows),'volume_m3':volume,'ARE_pct':abs(volume-args.reference_volume)/args.reference_volume*100 if args.reference_volume else None,'segmentation_seconds':segmentation_seconds,'settings':extra,'graph_sample_step_m':.01,'small_branch_min_points':6})
        print('Volume: %.9f m^3; parts: %d'%(volume,len(rows)))
    except BaseException as e:
        save(args.output/'failure.json',{'complete':False,'error':str(e)});raise
if __name__=='__main__':main()
