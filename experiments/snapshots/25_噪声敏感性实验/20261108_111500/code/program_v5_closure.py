# -*- coding: utf-8 -*-
"""原始PCD→内存分割→最长主轴切片→体积汇总；开放弧保护+共享Volume运行锁。
直接在VSCode运行，依赖numpy、scipy、open3d、matplotlib。
截面积v4：闭合支撑分域+开放弧全局回退，运行前持有共享锁；分割/PCA不变。未执行模型测试。
"""
# ==================== 在这里修改路径 ====================
INPUT_PCD = 'E:\\多分支点云\\Blender模型转成的pcd彩色点云及对应的体积文件（0.005m）\\主根型少量粗根分支体_零壁厚封闭.pcd'
OUTPUT_FOLDER = r'E:\多分支点云\Volume'  # 固定结果目录；每次成功读取输入后先清空内部所有旧结果
# ==================== 分割参数 ====================
WORKING_VOXEL = 0.025
DETAIL_VOXEL = 0.0125
CORE_FACTOR = 0.62
MIN_REGION_FRACTION = 0.004
ROOT_SAFETY_MARGIN_M = 0.015
RECURSIVE_MIN_LENGTH_M = 0.12
RECURSIVE_MAX_DEPTH = 5
ENABLE_SECTION_ROOT_SEARCH = True
# ==================== 表面闭合性检查 ====================
ENABLE_SURFACE_CLOSURE_GATE = True
SURFACE_CLOSURE_VOXEL = 0.03  # 降采样体素m；按米级、0.003-0.005m采样标定
SURFACE_CLOSURE_MAX_RESULTANT = 0.05  # 法向合矢量长度R阈值；超过视为非闭合/单侧表面
SURFACE_CLOSURE_KNN = 30  # 法向估计近邻数
SURFACE_CLOSURE_MIN_POINTS = 500  # 降采样后最少点数
# ==================== 切片与体积参数 ====================
THICKNESS = 0.02  # 切片步长m
D_SHORT = 0.005  # 常规取点半宽m，不是积分步长
AREA_METHOD = 'component_radial_fit'  # 新模式；radial_outer/legacy_polar保留作对照
ANGULAR_BINS = 180  # 外缘轮廓角度分箱
EXPAND_SPARSE_INTERIOR = True
MIN_SLICE_POINTS = 12
RADIUS_VALUE = 15.0  # 仅legacy_polar使用
END_LAYERS = 2  # 仅legacy_polar使用
MIN_POINTS_ALPHA = 500  # 仅legacy_polar使用
TOP_BAND_WIDTH = 0.01  # 实际最高层单侧取点宽度m
# ==================== 截面分域与带宽修正（新模式） ====================
COMPONENT_GAP_M = 0.0           # 0自动；指定正值则作为2D连通半径m
COMPONENT_GAP_FACTOR = 4.0      # 自动连通距离系数，不是体积补偿系数
FIT_NEIGHBOR_BINS = 1          # 局部拟合使用左右相邻角度箱
FIT_MIN_POINTS = 8
FIT_MAX_REL_RESIDUAL = 0.03    # 拟合残差保护，不可靠时保留该顶点的观测外缘
ALLOW_COMPONENT_BAND_EXPANSION = False  # 新模式默认不扩大稀疏层取点带
# 拟合要求切面两侧有数据；仅插值，不做单侧外推，不按参考体积校准。
# ==================== 开放弧保护（新模式） ====================
GUARD_OPEN_COMPONENTS = True   # 仅可靠闭合分量分开计面积；开放弧/碎片层回退全局轮廓
MAX_UNRESOLVED_POINT_FRACTION = 0.02
# 关闭GUARD_OPEN_COMPONENTS可复现上一版无保护分域，仅用于对照。
# ==================== 最终分析与显示 ====================
OPEN_VIEWER = True
SAVE_ALL_SLICES = True
REPRESENTATIVE_SLICES = 5
VIEW_MAX_POINTS = 100000
POINT_SIZE = 2.0
# SAVE_ALL_SLICES保存的是最终切片分析资料，不保存分割标签或部件PCD。
# 以上参数保留现用值。Volume路径受保护；输入PCD不能放在Volume内。
# ==================== 以下通常无需修改 ====================
_VOLUME_DIRECTORY = r'E:\多分支点云\Volume'
CUT_OFFSET_VOXELS = 0.0
ROOT_AREA_GROWTH_LIMIT = 2.5
ROOT_MAX_CORE_GROWTH = 0.1
_IMPLEMENTATION_SOURCES = {'segmentation_sha256': 'e58e6a69c4c74f2a45746433e2398f2eb7858632a121d1e5d23963f99fb1f9bf', 'volume_sha256': '7a946cdcbebf1c2bb5f08ffdf315a002eb8fed2175b8c46191a6e52c4db7e45b'}
from pathlib import Path
from datetime import datetime
import json
import time
import colorsys
import shutil
import tempfile
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree,ConvexHull,QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy import ndimage
from collections import Counter
import argparse,csv,hashlib,json,math,shutil,tempfile,uuid
from scipy.spatial import cKDTree,Delaunay,ConvexHull,QhullError
from scipy.sparse.csgraph import connected_components
import traceback
import threading
from contextlib import contextmanager
_IN_PROCESS_VOLUME_LOCK = threading.Lock()
_VOLUME_LOCK_HELD = False


class SurfaceClosureError(RuntimeError):
    """Raised when the input cloud does not look like a closed surface."""
    def __init__(self,metrics):
        self.metrics=metrics
        super().__init__("Surface closure check failed: normal_resultant=%.4f > %.4f; volume refused" %
            (metrics.get('normal_resultant',float('nan')),SURFACE_CLOSURE_MAX_RESULTANT))


def thickness_proxy(points,scale):
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    normals=np.asarray(cloud.normals)
    tree=cKDTree(points)
    thickness=np.full(len(points),np.nan)
    max_ray=float(np.ptp(points,axis=0).max())*.70
    for sign in [-1,1]:
        remaining=np.arange(len(points))
        for distance in np.arange(4*scale,max_ray+scale,scale):
            if not len(remaining):break
            probe=points[remaining]+sign*normals[remaining]*distance
            error,nearest=tree.query(probe,workers=-1)
            delta=points[nearest]-points[remaining]
            separation=np.linalg.norm(delta,axis=1)
            dot=np.abs(np.einsum('ij,ij->i',normals[nearest],normals[remaining]))
            aligned=np.abs(np.einsum('ij,ij->i',delta,normals[remaining]))/np.maximum(separation,1e-12)
            hit=(error<1.25*scale)&(separation>3*scale)&(dot>.6)&(aligned>.90)
            if np.any(hit):
                idx=remaining[hit];value=separation[hit]
                thickness[idx]=np.fmin(thickness[idx],value)
            remaining=remaining[~hit]
    valid=np.isfinite(thickness)
    fraction=float(valid.mean())
    if fraction<.40:raise ValueError('Opposing-surface evidence too sparse for core/protrusion mode; use geometry or inspect missing data')
    if not valid.all():
        thickness[~valid]=thickness[valid][cKDTree(points[valid]).query(points[~valid])[1]]
    _,neighbors=tree.query(points,k=min(13,len(points)),workers=-1)
    for _ in range(3):thickness=np.median(thickness[neighbors],axis=1)
    return thickness,fraction,neighbors

def extract_components(graph,mask):
    idx=np.flatnonzero(mask)
    if not len(idx):return []
    _,component=connected_components(graph[idx][:,idx],directed=False)
    return [idx[component==i] for i in np.unique(component)]

def segment_body_appendages(points,working_voxel=.025,core_factor=.62,min_part_fraction=.004):
    if working_voxel<=0 or not 0<core_factor<1 or not 0<min_part_fraction<.2:
        raise ValueError('working voxel must be positive, core factor in (0,1), minimum fraction in (0,0.2)')
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    reduced=canonical_points(np.asarray(cloud.voxel_down_sample(working_voxel).points))
    graph=surface_graph(reduced,working_voxel)
    if connected_components(graph,directed=False)[0]!=1:raise ValueError('Surface graph is not connected')
    diameter,evidence,neighbors=thickness_proxy(reduced,working_voxel)
    threshold=float(np.quantile(diameter,.85)*core_factor)
    core=diameter>=threshold
    groups=extract_components(graph,core)
    if not groups:raise ValueError('No core surface found')
    primary=max(groups,key=len)
    core[:]=False;core[primary]=True
    # A short graph closing repairs small holes in the core mask. A conservative
    # dilation moves each attachment into a stable connected root neighborhood.
    for _ in range(2):core=np.any(core[neighbors],axis=1)
    for _ in range(1):core=np.all(core[neighbors],axis=1)
    threshold_count=max(30,int(len(reduced)*min_part_fraction))
    parts=extract_components(graph,~core)
    kept=[]
    for idx in parts:
        p=reduced[idx];_,s,_=np.linalg.svd(p-p.mean(axis=0),full_matrices=False)
        aspect=float(s[0]/max(s[1],1e-12)) if len(s)>1 else 0.
        # Thick compact caps are part of the core, not independent appendages.
        if len(idx)<threshold_count or (aspect<1.65 and np.median(diameter[idx])>threshold*.85):
            core[idx]=True
        else:kept.append(idx)
    labels_small=np.zeros(len(reduced),dtype=np.int16)
    branch_geometry=[]
    core_center=reduced[core].mean(axis=0)
    for ident,idx in enumerate(sorted(kept,key=lambda g:-len(g)),1):
        labels_small[idx]=ident
        # The attachment boundary provides a local centerline starting point.
        adjacent=graph[idx][:,np.flatnonzero(core)].getnnz(axis=1)>0
        attachment=reduced[idx[adjacent]].mean(axis=0) if adjacent.any() else reduced[idx[np.argmin(np.linalg.norm(reduced[idx]-core_center,axis=1))]]
        _,_,axes=np.linalg.svd(reduced[idx]-reduced[idx].mean(axis=0),full_matrices=False)
        direction=axes[0]
        if direction.dot(reduced[idx].mean(axis=0)-attachment)<0:direction=-direction
        # Start at the actual root. A global PCA order can start at a horn/ear
        # tip and point the root cutting plane in the wrong direction.
        seeds=np.flatnonzero(adjacent)
        if not len(seeds):seeds=np.array([int(np.argmin(np.linalg.norm(reduced[idx]-attachment,axis=1)))])
        geodesic=dijkstra(graph[idx][:,idx],directed=False,indices=seeds,min_only=True)
        if not np.isfinite(geodesic).all():raise ValueError('Disconnected protrusion graph')
        width=max(3*working_voxel,float(geodesic.max())/15)
        bands=np.floor(geodesic/width).astype(int)
        line=np.vstack((attachment,np.array([reduced[idx[bands==b]].mean(axis=0) for b in np.unique(bands)])))
        if len(line)<2:line=np.array([attachment,reduced[idx].mean(axis=0)])
        if len(line)>3:line[1:-1]=ndimage.gaussian_filter1d(line,.7,axis=0)[1:-1]
        branch_geometry.append((ident,line))
    nodes=[{'id':0,'type':'junction','position':core_center.tolist()}];branches=[]
    for ident,line in branch_geometry:
        # Keep a separate attachment node so no imaginary line through the core
        # is mistaken for an independent slicing branch.
        start=len(nodes);nodes.append({'id':start,'type':'junction','position':line[0].tolist()})
        end=len(nodes);nodes.append({'id':end,'type':'endpoint','position':line[-1].tolist()})
        branches.append({'id':ident,'start_node':start,'end_node':end,'length':float(np.linalg.norm(np.diff(line,axis=0),axis=1).sum()),'points':line.tolist()})
    nearest=cKDTree(reduced);labels=np.empty(len(points),dtype=np.int16)
    for start in range(0,len(points),200000):labels[start:start+200000]=labels_small[nearest.query(points[start:start+200000],workers=-1)[1]]
    skeleton={'nodes':nodes,'branches':branches,'method':'opposing-surface thickness core and connected protrusions',
              'label_names':{'0':'主体区域'},'voxel_size':working_voxel,'surface_graph_points':len(reduced),
              'core_diameter_threshold':threshold,'ray_evidence_fraction':evidence,
              'part_count':len(kept)+1,'assumption':'surface-only thickness proxy, no species rules; opposite-side coverage required'}
    return labels,skeleton,len(reduced)

def refine_connections(points,labels,skeleton,scale=.025,offset_voxels=1.5,root_search_factor=1.25,area_growth_limit=2.5,max_core_growth=.10,safety_margin=.015):
    if root_search_factor<0 or area_growth_limit<=1:raise ValueError('Invalid root search parameters')
    reduced=np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(scale).points)
    original=labels[cKDTree(points).query(reduced,workers=-1)[1]]
    graph=surface_graph(reduced,scale);row,col=graph.nonzero()
    planes=[];accepted_parts={};part_trees={};seed_nodes={}
    for ident in sorted(set(map(int,original))-{0}):
        idx=np.flatnonzero(original==ident)
        boundary=np.unique(row[(original[row]==ident)&(original[col]==0)])
        record={'label':ident,'status':'not_refined'}
        if len(boundary)<8:
            record['reason']='Too few attachment samples';planes.append(record);continue
        bd=reduced[boundary];center=np.median(bd,axis=0)
        away=reduced[idx].mean(axis=0)-center
        if np.linalg.norm(away)<scale:away=reduced[idx[np.argmax(np.linalg.norm(reduced[idx]-center,axis=1))]]-center
        away/=max(np.linalg.norm(away),1e-12)
        normals=[away]
        branch=next((b for b in skeleton['branches'] if b['id']==ident),None)
        if branch:
            line=np.asarray(branch['points']);root=int(np.argmin(np.linalg.norm(line-center,axis=1)))
            normals.extend(line[min(root+k,len(line)-1)]-line[root] for k in [1,2,4])
        for sample in [bd,reduced[idx]]:
            _,_,axes=np.linalg.svd(sample-sample.mean(axis=0),full_matrices=False);normals.extend(axes)
        candidates=[]
        for normal in normals:
            norm=np.linalg.norm(normal)
            if norm<1e-8:continue
            normal=normal/norm
            if normal@away<0:normal=-normal
            if normal@away<.25:continue
            if not any(abs(normal@n)>.995 for n in candidates):candidates.append(normal)
        distance=cKDTree(reduced[idx]).query(reduced,workers=-1)[0]
        extent=max(np.linalg.norm(bd-center,axis=1).max(),4*scale)
        candidate=(original==ident)|((original==0)&(distance<max(.7*extent,5*scale))&
                                    (np.linalg.norm(reduced-center,axis=1)<4*extent))
        seed=int(idx[np.argmax(np.linalg.norm(reduced[idx]-center,axis=1))]);best=None
        for normal in candidates:
            projection=reduced@normal;root_projection=bd@normal
            levels=np.unique(np.quantile(root_projection,[.15,.35,.5,.65,.85])+offset_voxels*scale)
            for level in levels:
                allowed=candidate&(projection>level)
                if not allowed[seed]:continue
                sub=np.flatnonzero(allowed)
                _,groups=connected_components(graph[sub][:,sub],directed=False)
                retained=sub[groups==groups[np.searchsorted(sub,seed)]]
                mask=np.zeros(len(reduced),bool);mask[retained]=True
                kept=int(mask[idx].sum())/len(idx);added=int(np.sum(mask&(original==0)))/len(idx)
                if kept<.80 or added>max_core_growth:continue
                edge=mask[row]&~mask[col]&((original[col]==0)|(original[col]==ident))
                if edge.sum()<8:continue
                signed_mid=(projection[row[edge]]+projection[col[edge]])*.5-level
                bad=float(np.mean(np.abs(signed_mid)>1.6*scale))
                score=100*bad+2*(1-kept)+added+.02*abs(level-np.median(root_projection))/scale
                if best is None or score<best[0]:best=(score,mask,normal.copy(),float(level),bad,kept,added)
        if best is None or best[4]>.015:
            record['reason']='No plane isolates the region without a nonplanar side interface'
            planes.append(record);continue
        _,mask,normal,level,bad,kept,added=best
        initial_level=level;initial_normal=normal.copy()
        initial_center=center+normal*(level-center@normal)
        def section_area(region,current_level,plane_normal=None):
            n=normal if plane_normal is None else plane_normal
            e=region[row]&~region[col]&((original[col]==0)|(original[col]==ident))
            if e.sum()<8:return None
            mid=(reduced[row[e]]+reduced[col[e]])*.5
            error=np.abs(mid@n-current_level)
            invalid=float(np.mean(error>1.6*scale))
            if invalid>.015:return None
            reference=np.eye(3)[np.argmin(np.abs(n))]
            u=np.cross(n,reference);u/=np.linalg.norm(u);v=np.cross(n,u)
            uv=np.column_stack((mid@u,mid@v))
            try:area=float(ConvexHull(uv).volume)
            except QhullError:return None
            return area,invalid
        initial_section=section_area(mask,level)
        history=[];stop_reason='root_search_disabled';initial_area=None;reference_area=None
        if initial_section is not None and root_search_factor>0:
            initial_area=initial_section[0]
            radius=max(np.sqrt(initial_area/np.pi),2*scale)
            _,singular,_=np.linalg.svd(reduced[idx]-reduced[idx].mean(axis=0),full_matrices=False)
            aspect=float(singular[0]/max(singular[1],1e-12))
            effective_factor=min(root_search_factor,1.0) if aspect<2.2 else root_search_factor
            effective_growth=min(area_growth_limit,2.2) if aspect<2.2 else area_growth_limit
            free_areas=[]
            projection=reduced@normal
            for shift in [radius,2*radius]:
                section=section_area((original==ident)&(projection>initial_level+shift),initial_level+shift)
                if section is not None:free_areas.append(section[0])
            reference_area=min(initial_area,float(np.median(free_areas))) if free_areas else initial_area
            max_depth=min(effective_factor*radius,.45*float(np.linalg.norm(reduced[idx]-center,axis=1).max()))
            expanded=(original==ident)|((original==0)&(distance<max(4*radius,8*scale))&
                                        (np.linalg.norm(reduced-center,axis=1)<max(5*radius,max_depth+3*radius)))
            initial_contacts=int(np.sum(mask[row]&(original[col]>0)&(original[col]!=ident)))
            core_center=reduced[original==0].mean(axis=0)
            core_out=reduced[idx].mean(axis=0)-core_center
            core_out/=max(np.linalg.norm(core_out),1e-12)
            lateral=core_out-(core_out@initial_normal)*initial_normal
            trials=[initial_normal,core_out,initial_normal+.35*lateral,initial_normal+.7*lateral]+candidates
            root_normals=[]
            for n in trials:
                n=n/max(np.linalg.norm(n),1e-12)
                if n@initial_normal<.65:continue
                if not any(n@q>.995 for q in root_normals):root_normals.append(n)
            chosen=(added,mask,normal.copy(),level,bad,kept,added,[],'root_search_disabled')
            best_score=added-.01
            for n in root_normals:
                projection=reduced@n;anchor=float(initial_center@n);trace=[]
                reason='maximum_root_search_distance';last_candidate=None
                for depth in np.arange(0,max_depth+scale*.1,scale):
                    test_level=anchor-depth;allowed=expanded&(projection>test_level)
                    if not allowed[seed]:reason='distal_seed_excluded';break
                    sub=np.flatnonzero(allowed)
                    _,groups=connected_components(graph[sub][:,sub],directed=False)
                    retained=sub[groups==groups[np.searchsorted(sub,seed)]]
                    proposed=np.zeros(len(reduced),bool);proposed[retained]=True
                    keep_fraction=float(proposed[idx].mean())
                    grow_fraction=float(np.sum(proposed&(original==0))/len(idx))
                    section=section_area(proposed,test_level,n)
                    if section is None:
                        reason='nonplanar_or_open_interface'
                        if last_candidate is not None:break
                        continue
                    area,invalid=section
                    if area>max(initial_area,reference_area*effective_growth):reason='cross_section_expansion_into_core';break
                    contacts=int(np.sum(proposed[row]&(original[col]>0)&(original[col]!=ident)))
                    if contacts>initial_contacts+12:reason='merging_with_another_protrusion';break
                    if keep_fraction<.9 or grow_fraction>max_core_growth:reason='excessive_region_change';break
                    trace.append({'shift_m':float(depth),'section_hull_area':area,'core_growth_fraction':grow_fraction})
                    score=grow_fraction-.01*area/initial_area-.05*(1-keep_fraction)
                    if score>best_score:
                        best_score=score
                        last_candidate=(score,proposed,n.copy(),float(test_level),invalid,keep_fraction,grow_fraction,list(trace))
                if last_candidate is not None:
                    chosen=(*last_candidate,reason)
            _,mask,normal,level,bad,kept,added,history,stop_reason=chosen
        plane_center=center+normal*(level-center@normal)
        detected_center=plane_center.copy()
        # Stay outside the estimated root rather than selecting the innermost
        # possible cut. The margin is an estimate, not true-root accuracy.
        margin=max(safety_margin,.5*scale) if safety_margin>0 else 0.
        if margin:
            remaining=np.flatnonzero(mask&((reduced-plane_center)@normal>margin))
            if len(remaining) and seed in remaining:
                _,component=connected_components(graph[remaining][:,remaining],directed=False)
                kept_nodes=remaining[component==component[np.searchsorted(remaining,seed)]]
                if len(kept_nodes)>=.80*len(idx):
                    mask=np.zeros(len(reduced),bool);mask[kept_nodes]=True
                    plane_center=plane_center+normal*margin
                else:margin=0.
            else:margin=0.
        accepted_parts[ident]=mask;part_trees[ident]=cKDTree(reduced[mask])
        seed_nodes[ident]=seed
        record.update(status='refined',center=plane_center.tolist(),normal=normal.tolist(),
                      boundary_samples=len(boundary),nonplanar_edge_fraction=bad,
                      original_region_retained_fraction=kept,core_growth_fraction=added,
                      candidate_normals=len(candidates),offset_voxels=offset_voxels,
                      initial_cut_center=initial_center.tolist(),
                      initial_cut_normal=initial_normal.tolist(),
                      rootward_shift_m=float((initial_center-(center+normal*(level-center@normal)))@initial_normal),
                      root_plane_tilt_degrees=float(np.degrees(np.arccos(np.clip(initial_normal@normal,-1,1)))),
                      initial_section_hull_area=initial_area,
                      free_section_reference_area=reference_area,
                      root_search_steps=history,root_stop_reason=stop_reason,
                      estimated_root_cut_center=detected_center.tolist(),safety_margin_m=float(margin),
                      note='Connected distal component; whole-interface coplanarity check; no points added.')
        planes.append(record)
    # Eliminate competing claims to the same core cells by withdrawing cuts,
    # never by assigning those cells to whichever branch happens to be nearest.
    by_id={p['label']:p for p in planes if p['status']=='refined'}
    for _ in range(40):
        count=np.zeros(len(reduced),dtype=np.int16)
        for mask in accepted_parts.values():count+=mask
        conflict=count>1
        if not conflict.any():break
        changed=False
        for ident in sorted(accepted_parts):
            old=accepted_parts[ident]
            if not np.any(old&conflict):continue
            p=by_id[ident];n=np.asarray(p['normal']);center=np.asarray(p['center'])
            step=max(safety_margin,.5*scale)
            remain=np.flatnonzero(old&((reduced-center)@n>step))
            seed=seed_nodes[ident]
            if not len(remain) or seed not in remain:continue
            _,component=connected_components(graph[remain][:,remain],directed=False)
            retained=remain[component==component[np.searchsorted(remain,seed)]]
            if len(retained)<.80*np.sum(original==ident):continue
            new=np.zeros(len(reduced),bool);new[retained]=True
            accepted_parts[ident]=new;p['center']=(center+n*step).tolist()
            p['overlap_retreat_m']=p.get('overlap_retreat_m',0.)+step;changed=True
        if not changed:break
    count=np.zeros(len(reduced),dtype=np.int16)
    for mask in accepted_parts.values():count+=mask
    if np.any(count>1):
        # A safe coherent split could not be found. Retain coarse ownership for
        # each affected region and report the fallback explicitly.
        conflict=count>1
        for ident in list(accepted_parts):
            if np.any(accepted_parts[ident]&conflict):
                by_id[ident]['status']='not_refined';by_id[ident]['reason']='Competing core ownership; reverted to coarse partition'
                del accepted_parts[ident]
    part_trees={i:cKDTree(reduced[mask]) for i,mask in accepted_parts.items()}
    for ident,mask in accepted_parts.items():
        p=by_id[ident]
        p['rootward_shift_m']=float((np.asarray(p['initial_cut_center'])-np.asarray(p['center']))@np.asarray(p['initial_cut_normal']))
        p['final_core_growth_fraction']=float(np.sum(mask&(original==0))/max(1,np.sum(original==ident)))
        p['total_safety_retreat_m']=p.get('safety_margin_m',0.)+p.get('overlap_retreat_m',0.)
    cleaned=original.copy();owner_score=np.full(len(reduced),np.inf)
    for ident in accepted_parts:cleaned[original==ident]=0
    for ident,mask in accepted_parts.items():
        distance=cKDTree(reduced[original==ident]).query(reduced[mask],workers=-1)[0]
        where=np.flatnonzero(mask);win=distance<owner_score[where]
        cleaned[where[win]]=ident;owner_score[where[win]]=distance[win]
    nearest=cKDTree(reduced);result=np.empty(len(points),dtype=np.int16)
    for start in range(0,len(points),150000):
        chunk=points[start:start+150000];nn=nearest.query(chunk,workers=-1)[1]
        base=cleaned[nn].copy();claim_count=np.zeros(len(chunk),dtype=np.int16);claim_id=np.zeros(len(chunk),dtype=np.int16)
        for plane in planes:
            if plane['status']!='refined':continue
            ident=plane['label'];signed=(chunk-np.asarray(plane['center']))@np.asarray(plane['normal'])
            ownership=(original[nn]==0)|(original[nn]==ident)
            near=np.flatnonzero(ownership&(np.abs(signed)<1.25*scale))
            if not len(near):continue
            distance=part_trees[ident].query(chunk[near],workers=-1)[0]
            keep=distance<2*scale;near=near[keep];distance=distance[keep]
            negative=near[(signed[near]<=0)&(base[near]==ident)];base[negative]=0
            take=near[signed[near]>0]
            claim_count[take]+=1;claim_id[take]=ident
        base[claim_count==1]=claim_id[claim_count==1]
        # Keep an ambiguous sliver in the core instead of introducing nested
        # colored patches from nearest-distance competition.
        base[claim_count>1]=0
        result[start:start+len(chunk)]=base
    if set(np.unique(result))!=set(np.unique(labels)):raise ValueError('A region disappeared during plane refinement')
    return result,planes

def persistent_tips(graph, distance, minimum):
    """Zero-dimensional superlevel persistence, independent of distance bands."""
    n = len(distance)
    parent = np.arange(n)
    peak = np.arange(n)
    active = np.zeros(n, bool)
    records = []
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for v in np.argsort(-distance, kind='stable'):
        active[v] = True
        for w in graph.indices[graph.indptr[v]:graph.indptr[v+1]]:
            if not active[w]:
                continue
            a, b = find(v), find(w)
            if a == b:
                continue
            if distance[peak[a]] < distance[peak[b]]:
                a, b = b, a
            persistence = distance[peak[b]] - distance[v]
            if persistence >= minimum:
                records.append((int(peak[b]), float(distance[v]), float(persistence)))
            parent[b] = a
    return sorted(records, key=lambda x: -x[2])

def canonical_points(points):
    return points[np.lexsort((points[:,2],points[:,1],points[:,0]))]

def local_sampling(points):
    distance,neighbors=cKDTree(points).query(points,k=min(13,len(points)),workers=-1)
    spacing=np.median(distance[:,1:min(5,distance.shape[1])],axis=1)
    spacing=np.maximum(spacing,np.median(spacing)*.1)
    return spacing,distance,neighbors

def adaptive_surface_graph(points,scale):
    """Mutual neighbors with a local sampling distance, not a global 3*voxel."""
    spacing,distance,neighbors=local_sampling(points)
    count=neighbors.shape[1]-1
    row=np.repeat(np.arange(len(points)),count);col=neighbors[:,1:].ravel()
    length=distance[:,1:].ravel()
    keep=(length>0)&(length<=2.8*np.sqrt(spacing[row]*spacing[col]))
    graph=coo_matrix((length[keep],(row[keep],col[keep])),shape=(len(points),len(points))).tocsr()
    return graph.minimum(graph.T)

def surface_graph(points,scale):
    return adaptive_surface_graph(points,scale)

def component_from_seed(graph,mask,seed):
    result=np.zeros(len(mask),bool)
    if not mask[seed]:return result
    idx=np.flatnonzero(mask)
    _,cc=connected_components(graph[idx][:,idx],directed=False)
    result[idx[cc==cc[np.searchsorted(idx,seed)]]]=True
    return result

def edge_arrays(graph):
    row,col=graph.nonzero();keep=row<col
    return row[keep],col[keep]

def recursive_children(parent,child,depth):
    """Depth measures descent into a branch, not the number of its siblings."""
    return [(parent,depth),(child,depth+1)]

def branch_distance_fields(graph,seed,landmarks=4):
    """Geodesic farthest-point landmarks cover daughters in different directions."""
    fields=[];nearest=None;origins=[]
    for _ in range(min(landmarks,graph.shape[0])):
        if seed in origins:break
        field=dijkstra(graph,directed=False,indices=seed)
        if not np.isfinite(field).all():break
        origins.append(seed);fields.append(field)
        nearest=field.copy() if nearest is None else np.minimum(nearest,field)
        seed=int(np.argmax(nearest))
    return fields

def attachment_evidence(q,mask,center,normal,radius):
    """Do not split a straight, similarly thick tube into arbitrary segments."""
    delta=q-center;signed=delta@normal
    radial=np.linalg.norm(delta-np.outer(signed,normal),axis=1)
    inside=mask&(signed>.4*radius)&(signed<2*radius)&(radial<3*radius)
    outside=(~mask)&(signed<-.4*radius)&(signed>-2*radius)&(radial<3*radius)
    if inside.sum()<12 or outside.sum()<12:return False
    a=delta[inside].mean(axis=0);b=-delta[outside].mean(axis=0)
    cosine=float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20))
    widening=float(np.quantile(radial[outside],.90))/max(radius,1e-20)
    return cosine<np.cos(np.deg2rad(25)) or widening>1.6

def junction_exits(q,graph,center,radius):
    """A supplemental fork needs three substantial surface exits in a shell."""
    distance=np.linalg.norm(q-center,axis=1)
    counts=[]
    for factor in [1.5,2.,2.5]:
        ids=np.flatnonzero((distance>factor*radius)&(distance<(factor+1)*radius))
        if len(ids)<36:counts.append(0);continue
        _,cc=connected_components(graph[ids][:,ids],directed=False)
        sizes=np.bincount(cc)
        counts.append(int(np.sum(sizes>=max(12,.04*len(ids)))))
    return max(counts)

def section_info(q,edges,mask,center,normal,spacing):
    row,col=edges;cross=mask[row]!=mask[col]
    if cross.sum()<8:return None
    samples=(q[row[cross]]+q[col[cross]])*.5
    noise=float(np.median(np.r_[spacing[row[cross]],spacing[col[cross]]]))
    if np.quantile(np.abs((samples-center)@normal),.99)>1.8*noise:return None
    axis=np.eye(3)[np.argmin(np.abs(normal))]
    u=np.cross(normal,axis);u/=np.linalg.norm(u);v=np.cross(normal,u)
    xy=np.column_stack(((samples-center)@u,(samples-center)@v))
    # A single tube should have one rim. Multiple distant contours mean that
    # the same halfspace has reached another limb or a compound junction.
    distance,nn=cKDTree(xy).query(xy,k=min(7,len(xy)))
    a=np.repeat(np.arange(len(xy)),nn.shape[1]-1);b=nn[:,1:].ravel()
    valid=distance[:,1:].ravel()<2.7*noise
    rim=coo_matrix((np.ones(valid.sum()),(a[valid],b[valid])),shape=(len(xy),len(xy))).tocsr()
    _,cc=connected_components(rim.maximum(rim.T),directed=False)
    sizes=np.bincount(cc)
    if np.sum(sizes>=max(5,.08*len(xy)))>1:return None
    try:area=float(ConvexHull(xy).volume)
    except QhullError:return None
    radius=np.sqrt(area/np.pi)
    if radius<1.2*noise:return None
    centroid=np.mean(xy,axis=0)
    covariance=np.cov((xy-centroid).T)
    values,vectors=np.linalg.eigh(covariance)
    if values[0]<=1e-12:return None
    white=(xy-centroid)@vectors/np.sqrt(values)
    angle=np.arctan2(white[:,1],white[:,0])
    coverage=len(np.unique(np.floor((angle+np.pi)/(2*np.pi)*12).astype(int)%12))/12
    if coverage<.66:return None
    return {'area':area,'radius':float(radius),'minor_radius':float(radius*(values[0]/values[1])**.25),'noise':noise,'rim_samples':len(samples),
            'coverage':coverage,'center':center+centroid[0]*u+centroid[1]*v}

def evaluate_plane(q,graph,edges,spacing,center,normal,seed):
    positive=(q-center)@normal>=0
    mask=component_from_seed(graph,positive,seed)
    if mask.sum()<12 or (~mask).sum()<12:return None
    measured=section_info(q,edges,mask,center,normal,spacing)
    return (mask,positive,measured) if measured is not None else None

def trace_attachment(q,graph,edges,spacing,center,normal,seed,basin,
                     margin,maximum,protect=None,tapered=True):
    """Allow only a short geometric collar outside the persistent branch basin."""
    first=evaluate_plane(q,graph,edges,spacing,center,normal,seed)
    if first is None:return None
    radius=first[2]['radius'];noise=first[2]['noise']
    # Section window and search steps follow branch radius; the sample spacing
    # is only a lower bound imposed by the available geometric resolution.
    step=max(.12*radius,.5*noise)
    maximum=min(maximum,4*radius)
    weights=spacing**2;basin_area=float(weights[basin].sum())
    boundary=basin[edges[0]]!=basin[edges[1]]
    roots=np.unique(np.r_[edges[0][boundary],edges[1][boundary]])
    collar_distance=cKDTree(q[roots]).query(q,workers=-1)[0] if len(roots) else np.linalg.norm(q-center,axis=1)
    history=[];best=None;stop='search_limit'
    def evaluate(depth):
        c=center-normal*depth
        result=evaluate_plane(q,graph,edges,spacing,c,normal,seed)
        if result is None:return None,'invalid_or_multiple_rims'
        mask,positive,info=result
        if protect is not None and np.any(mask&protect):return None,'other_branch'
        if weights[mask&basin].sum()<.80*basin_area:return None,'lost_branch'
        extra=mask&~basin
        # A short geodesic tip basin may cover only the distal part. Allow a
        # bounded root collar if the complete section stays narrow and centred.
        spill=float(weights[extra].sum()/max(basin_area,1e-20))
        allowance=.35
        if tapered and info['radius']<=1.30*radius:
            allowance+=min(.85,.85*depth/max(2*radius,noise))
        if spill>allowance:return None,'basin_leakage'
        if np.any(extra) and np.quantile(collar_distance[extra],.98)>1.5*radius:
            return None,'outside_root_collar'
        if info['radius']>radius*(2.6 if tapered else 1.4):return None,'section_expansion'
        if len(history)>=3:
            recent=history[-4:]
            slope=max(0.,min(.8,float(np.polyfit([h['depth'] for h in recent],[h['radius'] for h in recent],1)[0])))
            prediction=recent[-1]['radius']+slope*(depth-recent[-1]['depth'])
            if info['radius']>prediction+max(noise,.2*prediction):return None,'radius_trend_break'
            if np.linalg.norm(info['center']-(center-normal*depth))>1.2*info['radius']:
                return None,'section_center_drift'
        return (c,result),'stable'
    stable=0.;rejected=None
    for depth in np.arange(0,maximum+step*.1,step):
        value,reason=evaluate(float(depth))
        if value is None:stop=reason;rejected=float(depth);break
        c,result=value;best=value;stable=float(depth)
        history.append({'depth':stable,'radius':result[2]['radius'],'area':result[2]['area']})
    if best is None:return None
    if rejected is not None:
        lo,hi=stable,rejected
        for _ in range(4):
            mid=(lo+hi)*.5;value,_=evaluate(mid)
            if value is None:hi=mid
            else:lo=mid;best=value
    found=float((center-best[0])@normal)
    retreat=max(.5*noise,min(margin,.25*radius))
    final_center=center-normal*max(0.,found-retreat)
    final=evaluate_plane(q,graph,edges,spacing,final_center,normal,seed)
    if final is None:return None
    return final_center,final,{'step_m':step,'radius_m':radius,'local_spacing_m':noise,
        'retreat_m':retreat,'rootward_shift_m':float((center-final_center)@normal),
        'stop_reason':stop,'section_trace':history}

def cut_record(parent,child,ids,result,center,normal,extra=None):
    mask,positive,info=result
    record={'parent':int(parent),'child':int(child),'status':'split',
        'center':center.tolist(),'normal':normal.tolist(),'section_radius_m':info['radius'],
        'local_spacing_m':info['noise'],'angular_coverage':info['coverage'],
        '_positive_indices':ids[positive],'_selected_positive':mask[positive]}
    if extra:record.update(extra)
    return record

def primary_candidate(q,g,spacing,own,proposal,protect):
    """Use a local attachment rim when the old coarse-plane solver fails."""
    edges=edge_arrays(g);row,col=edges
    cross=own[row]!=own[col]
    boundary=np.unique(np.r_[row[cross],col[cross]])
    boundary=boundary[own[boundary]]
    if len(boundary)<8:return None
    origin=q[boundary].mean(axis=0)
    radius=max(float(np.sqrt(np.mean(np.sum((q[boundary]-origin)**2,axis=1)))),float(np.median(spacing))*2)
    local=own&(np.linalg.norm(q-origin,axis=1)<3*radius)
    direction=q[local].mean(axis=0)-origin if local.sum()>8 else q[own].mean(axis=0)-origin
    direction/=max(np.linalg.norm(direction),1e-12)
    _,_,axes=np.linalg.svd(q[boundary]-origin,full_matrices=False)
    choices=[]
    if proposal['status']=='refined':
        choices.append((np.asarray(proposal['center'],float),np.asarray(proposal['normal'],float)))
    for normal in [direction,axes[-1]]:
        normal=normal.copy()
        if normal@direction<0:normal=-normal
        if normal@direction<.15:continue
        for offset in [0.,.25*radius,.5*radius,.8*radius]:choices.append((origin+normal*offset,normal))
    weights=spacing**2;own_area=weights[own].sum();best=None
    for center,normal in choices:
        normal=normal/max(np.linalg.norm(normal),1e-12)
        seed=np.flatnonzero(own)[np.argmax((q[own]-center)@normal)]
        result=evaluate_plane(q,g,edges,spacing,center,normal,seed)
        if result is None:continue
        mask=result[0]
        retained=weights[mask&own].sum()/own_area
        leakage=weights[mask&~own].sum()/own_area
        if retained<.80 or leakage>.35 or np.any(mask&protect):continue
        score=2*(1-retained)+2*leakage+.05*np.linalg.norm(center-origin)/radius
        if best is None or score<best[0]:best=(score,center,normal,seed,result)
    return best[1:] if best is not None else None

def adaptive_partition(points,rough,planes,detail,margin,min_length,max_depth,min_fraction,trace_roots=True):
    p=canonical_points(np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(detail).points))
    graph=adaptive_surface_graph(p,detail)
    spacing,_,_=local_sampling(p)
    hints=rough[cKDTree(points).query(p,workers=-1)[1]]
    labels=np.zeros(len(p),np.int32);events=[];review=[]
    # Primary regions are cut sequentially from region 0. Every later cut acts
    # only on its actual parent, so unrelated limbs cannot compete for points.
    for proposal in planes:
        ident=int(proposal['label'])
        ids=np.flatnonzero(labels==0);q=p[ids];g=graph[ids][:,ids]
        own=hints[ids]==ident
        if own.sum()<20:continue
        edges=edge_arrays(g);s=spacing[ids]
        protect=(hints[ids]!=0)&~own
        initial=primary_candidate(q,g,s,own,proposal,protect)
        if initial is None:
            review.append({'label':ident,'reason':'invalid_primary_section'});continue
        center,normal,seed,initial=initial
        traced=trace_attachment(q,g,edges,s,center,normal,seed,own,margin,
            maximum=3*initial[2]['radius'],protect=protect,tapered=False) if trace_roots else None
        if traced is not None:center,result,trace=traced
        else:result=initial;trace={'stop_reason':'initial_plane_only'}
        if np.sum(result[0]&own)<.80*own.sum() or np.any(result[0]&protect):
            review.append({'label':ident,'reason':'primary_seed_conflict'});continue
        labels[ids[result[0]]]=ident
        events.append(cut_record(0,ident,ids,result,center,normal,{'stage':'primary','root_search':trace}))
    next_id=max(int(hints.max()),int(labels.max()))+1
    anchors={e['child']:np.array(e['center']) for e in events}
    queue=[(int(i),0) for i in np.unique(labels)]
    while queue:
        ident,depth=queue.pop(0);ids=np.flatnonzero(labels==ident)
        if depth>=max_depth or len(ids)<60:
            review.append({'label':ident,'reason':'depth_limit' if depth>=max_depth else 'insufficient_parent_points','depth':depth,'points':len(ids)})
            continue
        q=p[ids];g=graph[ids][:,ids];s=spacing[ids];edges=edge_arrays(g)
        if connected_components(g,directed=False)[0]!=1:
            review.append({'label':ident,'reason':'disconnected_parent'});continue
        origin=anchors.get(ident,q.mean(axis=0))
        seed=int(np.argmin(np.linalg.norm(q-origin,axis=1)))
        fields=branch_distance_fields(g,seed)
        candidates=[]
        local_minimum=min(min_length,max(.4*min_length,6*float(np.median(s))))
        for field_id,field in enumerate(fields):
            candidates.extend((field,tip,merge,persistence,field_id)
                for tip,merge,persistence in persistent_tips(g,field,local_minimum))
        candidates.sort(key=lambda t:(t[4]>=2,-t[3],float(q[t[1],0]),float(q[t[1],1]),float(q[t[1],2]),t[4]))
        _,_,parent_axes=np.linalg.svd(q-q.mean(axis=0),full_matrices=False)
        seen=set();rejections={};accepted=False;attempts=[];attempt=None
        def reject(reason):
            rejections[reason]=rejections.get(reason,0)+1
            if attempt is not None:
                reasons=attempt['rejections'];reasons[reason]=reasons.get(reason,0)+1
        for field,tip,merge,persistence,field_id in candidates:
            # The same tip in a different field can have a different root basin.
            key=(field_id,tip)
            if key in seen:continue
            seen.add(key)
            attempt={'tip_xyz':q[tip].tolist(),'persistence_m':float(persistence),
                     'field_id':field_id,'accepted':False,'rejections':{}}
            attempts.append(attempt)
            basin=component_from_seed(g,field>=merge+.2*s[tip],tip)
            if ident!=0 and basin[seed]:reject('contains_parent_anchor');continue
            if basin.sum()<max(20,min_fraction*len(q)) or (~basin).sum()<30:reject('insufficient_basin_points');continue
            cross=basin[edges[0]]!=basin[edges[1]]
            bd=np.unique(np.r_[edges[0][cross],edges[1][cross]])
            bd=bd[basin[bd]]
            if len(bd)<8:reject('insufficient_boundary_points');continue
            center=np.mean(q[bd],axis=0)
            far=basin&(field>merge+.35*persistence)&(field<merge+.75*persistence)
            if far.sum()<8:reject('insufficient_direction_support');continue
            direction=np.mean(q[far],axis=0)-center
            direction/=max(np.linalg.norm(direction),1e-12)
            _,_,axes=np.linalg.svd(q[bd]-center,full_matrices=False)
            _,_,part_axes=np.linalg.svd(q[basin]-q[basin].mean(axis=0),full_matrices=False)
            best=None
            for normal in [direction,axes[-1],part_axes[0]]:
                normal=normal.copy()
                if normal@direction<0:normal=-normal
                if normal@direction<.5:reject('normal_direction_mismatch');continue
                normal/=max(np.linalg.norm(normal),1e-12)
                for offset in [0.,.15*min_length,.30*min_length]:
                    c=center+normal*offset
                    result=evaluate_plane(q,g,edges,s,c,normal,tip)
                    if result is None:reject('invalid_or_incomplete_section');continue
                    mask,positive,info=result
                    # A geodesic maximum on a broad bulb is not automatically
                    # a narrow daughter branch. Reject cap-like half-head cuts.
                    # Broad but thin appendages are sized by their thin axis.
                    # Limit the relaxation so broad bulb caps remain rejected.
                    slender_radius=max(.65*info['radius'],info['minor_radius'])
                    if persistence<max(local_minimum,2*slender_radius):reject('persistence_vs_radius');continue
                    if np.ptp(q[mask]@normal)<2*slender_radius:reject('axial_length_vs_radius');continue
                    area=s**2;retained=area[mask&basin].sum()/area[basin].sum()
                    leakage=area[mask&~basin].sum()/area[basin].sum()
                    if retained<.78 or leakage>.20:reject('initial_basin_ownership');continue
                    score=2*(1-retained)+3*leakage+offset/max(info['radius'],1e-9)
                    if best is None or score<best[0]:best=(score,c,normal,result)
            if best is None:reject('no_safe_candidate_plane');continue
            _,center,normal,result=best
            if field_id>=2:
                r=max(.65*result[2]['radius'],result[2]['minor_radius'])
                if persistence<3.2*r:
                    reject('supplementary_not_persistent_enough');continue
                if abs(normal@parent_axes[0])>np.cos(np.deg2rad(25)):
                    reject('supplementary_straight_continuation');continue
                if junction_exits(q,g,center,result[2]['radius'])<3:
                    reject('supplementary_no_three_way_junction');continue
            traced=trace_attachment(q,g,edges,s,center,normal,tip,basin,margin,
                                    maximum=min(persistence,4*result[2]['radius']),tapered=True) if trace_roots else None
            if traced is not None:center,result,trace=traced
            else:trace={'stop_reason':'initial_plane_only'}
            mask=result[0]
            final_radius=max(.65*result[2]['radius'],result[2]['minor_radius'])
            if np.ptp(q[mask]@normal)<2*final_radius:
                reject('final_shape_not_slender');continue
            if ident!=0 and mask[seed]:reject('final_contains_parent_anchor');continue
            if not attachment_evidence(q,mask,center,normal,result[2]['radius']):
                reject('straight_tube_without_junction');continue
            # Protect the retained parent as well as the new branch. Reject
            # cuts that leave several substantial parent islands.
            remainder=np.flatnonzero(~mask)
            _,cc=connected_components(g[remainder][:,remainder],directed=False)
            sizes=np.bincount(cc)
            if np.sum(sizes>max(12,.03*len(q)))>1:reject('fragmented_parent');continue
            labels[ids[mask]]=next_id
            events.append(cut_record(ident,next_id,ids,result,center,normal,
                {'stage':'recursive','depth':depth,'persistence_m':persistence,'field_id':field_id,'root_search':trace}))
            anchors[next_id]=center;anchors.setdefault(ident,origin)
            # Removing a sibling does not add a level to the retained parent.
            queue.extend(recursive_children(ident,next_id,depth))
            attempt['accepted']=True;attempt['child']=next_id
            next_id+=1;accepted=True;break
        review.append({'label':ident,'depth':depth,'reason':'candidate_pass',
            'candidate_count':len(seen),'local_minimum_m':local_minimum,
            'rejections':rejections,'accepted':accepted,'candidates':attempts})
    return p,graph,labels,events,review

def replay_partition(points,working,events):
    """Apply an ordered cut tree, not a nearest-final-label patch repair."""
    labels=np.zeros(len(points),np.int32)
    for record in events:
        parent=record['parent'];child=record['child']
        center=np.asarray(record['center']);normal=np.asarray(record['normal'])
        ids=np.flatnonzero(labels==parent)
        positive=(points[ids]-center)@normal>=0
        candidates=ids[positive]
        if not len(candidates):continue
        support=record['_positive_indices'];selected=record['_selected_positive']
        if selected.all():labels[candidates]=child
        else:
            tree=cKDTree(working[support])
            for start in range(0,len(candidates),200000):
                idx=candidates[start:start+200000]
                nearest=tree.query(points[idx],workers=-1)[1]
                labels[idx[selected[nearest]]]=child
    return labels

def read_points(path):
    """Use Python Unicode file paths for PCD, avoiding legacy native-path issues."""
    path = Path(path)
    if path.suffix.lower() != '.pcd':
        # Open3D's legacy Windows I/O can fail on non-ASCII file paths.
        with tempfile.TemporaryDirectory(prefix='pointcloud_') as tmp:
            local = Path(tmp)/('input'+path.suffix)
            shutil.copyfile(path, local)
            return np.asarray(o3d.io.read_point_cloud(str(local)).points).copy()
    header = {}
    with path.open('rb') as f:
        while True:
            line = f.readline()
            if not line: raise ValueError('Incomplete PCD header')
            words = line.decode('ascii').strip().split()
            if not words or words[0].startswith('#'): continue
            header[words[0].upper()] = words[1:]
            if words[0].upper() == 'DATA': break
        fields = header['FIELDS']; sizes = list(map(int, header['SIZE']))
        types = header['TYPE']; counts = list(map(int, header.get('COUNT', ['1']*len(fields))))
        expected = int(header['POINTS'][0])
        if not (len(fields)==len(sizes)==len(types)==len(counts)):
            raise ValueError('Inconsistent PCD field definitions')
        if not all(k in fields for k in ('x','y','z')):
            raise ValueError('PCD lacks XYZ coordinates')
        mode = header['DATA'][0].lower()
        if mode == 'binary':
            kinds = {'F':'f', 'U':'u', 'I':'i'}
            descriptors = [(name, '<'+kinds[kind]+str(size), (count,))
                           for name, size, kind, count in zip(fields,sizes,types,counts)]
            records = np.fromfile(f, dtype=np.dtype(descriptors), count=expected)
            if len(records) != expected: raise ValueError('Truncated binary PCD')
            return np.column_stack([records[k][:,0] for k in ('x','y','z')]).astype(np.float64)
        if mode == 'ascii':
            data = np.loadtxt(f, ndmin=2)
            if len(data) != expected: raise ValueError('PCD point count mismatch')
            offsets = np.r_[0,np.cumsum(counts)]
            return data[:, [offsets[fields.index(k)] for k in ('x','y','z')]]
    # Compressed PCD is delegated to Open3D through a temporary ASCII path.
    with tempfile.TemporaryDirectory(prefix='pointcloud_') as tmp:
        local = Path(tmp)/'input.pcd'; shutil.copyfile(path,local)
        points = np.asarray(o3d.io.read_point_cloud(str(local)).points).copy()
        if len(points) != expected: raise ValueError('PCD point count mismatch')
        return points

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def unit(vector):
    vector=np.asarray(vector,dtype=float);length=np.linalg.norm(vector)
    if length<1e-14:raise ValueError('无有效方向')
    return vector/length

def pca_transform(points):
    center=points.mean(axis=0);values,axes=np.linalg.eigh(np.cov((points-center).T))
    order=np.argsort(values)[::-1];values=values[order];axes=axes[:,order]
    if values[0]<=1e-20:raise ValueError('全部点重合，无法计算主轴')
    normal=axes[:,0]
    if normal[np.argmax(np.abs(normal))]<0:normal=-normal
    axis=np.eye(3)[np.argmin(np.abs(normal))]
    u=unit(np.cross(normal,axis));v=np.cross(normal,u)
    frame=np.column_stack((u,v,normal))
    local=(points-center)@frame
    forward=np.eye(4);forward[:3,:3]=frame.T;forward[:3,3]=-frame.T@center
    inverse=np.eye(4);inverse[:3,:3]=frame;inverse[:3,3]=center
    return local,{'center':center.tolist(),'normal':normal.tolist(),'frame_columns_uvn':frame.tolist(),
        'pca_eigenvalues_m2':values.tolist(),'pca_axes_columns':axes.tolist(),
        'world_to_local':forward.tolist(),'local_to_world':inverse.tolist()}

def slice_positions(low,high,step):
    span=float(high-low)
    if span<0 or not np.isfinite([low,high,step]).all() or step<=0:raise ValueError('无效切片范围或步长')
    ratio=span/step;nearest=round(ratio)
    tolerance=64*np.finfo(float).eps*max(1.,abs(low),abs(high),abs(step))
    count=int(nearest if abs(span-nearest*step)<=tolerance else math.floor(ratio))
    regular=low+np.arange(count+1,dtype=float)*step
    if abs(regular[-1]-high)<=tolerance:regular[-1]=high
    return np.r_[regular,high]

def alpha_radius(xy,factor):
    # C++每隔floor(N/10)点抽样；距离数组含自身0和一个最近邻，取均方根。
    step=max(1,len(xy)//10);probe=xy[::step]
    distances=cKDTree(xy).query(probe,k=2)[0]
    return float(factor*np.sqrt(np.mean(np.sum(distances**2,axis=1))))

def alpha_boundary(xy,radius):
    """2D Delaunay circumradius <= alpha; alpha is a length, not its reciprocal."""
    if not np.isfinite(radius) or radius<=0:raise ValueError('α半径为零或无效')
    unique,first=np.unique(xy,axis=0,return_index=True)
    if len(unique)<3:raise ValueError('不同投影点不足3个')
    triangulation=Delaunay(unique)
    triangles=triangulation.simplices;p=unique[triangles]
    a=np.linalg.norm(p[:,1]-p[:,2],axis=1);b=np.linalg.norm(p[:,0]-p[:,2],axis=1);c=np.linalg.norm(p[:,0]-p[:,1],axis=1)
    cross=np.abs((p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,1,1]-p[:,0,1])*(p[:,2,0]-p[:,0,0]))
    circum=np.full(len(cross),np.inf);good=cross>1e-20
    circum[good]=a[good]*b[good]*c[good]/(2*cross[good])
    triangles=triangles[circum<=radius]
    if not len(triangles):return np.empty((0,2)),{'boundary_components':0,'non_cycle':False}
    edges=np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]]),axis=1)
    edges,counts=np.unique(edges,axis=0,return_counts=True);edges=edges[counts==1]
    vertices=np.unique(edges);graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(unique),len(unique))).tocsr()
    components=connected_components(graph[vertices][:,vertices].maximum(graph[vertices][:,vertices].T),directed=False)[0]
    degree=np.bincount(edges.ravel(),minlength=len(unique))[vertices]
    return xy[first[vertices]],{'boundary_components':int(components),'non_cycle':bool(np.any(degree!=2))}

def polar_fan_area(xy):
    if len(xy)<6:return 0.
    center=xy.mean(axis=0);delta=xy-center
    angles=np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi)
    order=np.argsort(angles,kind='stable');p=delta[order];n=np.roll(p,-1,axis=0)
    return float(.5*np.abs(p[:,0]*n[:,1]-p[:,1]*n[:,0]).sum(dtype=np.float64))

def contour_diagnostics(xy,area):
    """Warnings only. Never replace the user's area method."""
    flags=[]
    if len(xy)<6:return flags
    unique=np.unique(xy,axis=0)
    if len(unique)<6:return ['few_distinct_points']
    distance,nn=cKDTree(unique).query(unique,k=min(7,len(unique)))
    scale=float(np.median(distance[:,1:min(4,distance.shape[1])]))
    if scale>0:
        row=np.repeat(np.arange(len(unique)),nn.shape[1]-1);col=nn[:,1:].ravel()
        good=distance[:,1:].ravel()<=3*scale
        g=coo_matrix((np.ones(good.sum()),(row[good],col[good])),shape=(len(unique),len(unique))).tocsr()
        _,cc=connected_components(g.maximum(g.T),directed=False)
        if np.sum(np.bincount(cc)>=max(6,.05*len(unique)))>1:flags.append('possible_multiple_contours_or_hole')
    try:
        hull=float(ConvexHull(unique).volume)
        if area>hull*(1+1e-6):flags.append('fan_area_exceeds_convex_hull')
        if hull>0 and area<hull*.85:flags.append('possible_concavity_or_interior_points')
    except QhullError:flags.append('degenerate_contour')
    return flags

def integrate(positions,areas):
    positions=np.asarray(positions,float);areas=np.asarray(areas,float)
    if len(positions)!=len(areas) or not np.isfinite(areas).all() or np.any(areas<0):raise ValueError('面积数组无效')
    widths=np.diff(positions)
    if np.any(widths<0):raise ValueError('切片位置必须单调递增')
    contributions=widths*(areas[:-1]+areas[1:])*.5
    return float(math.fsum(map(float,contributions))),contributions

def radial_outer_contour(xy,bins):
    """Select one actual outermost point per angular sector, not all interior points.

    This is a single star-shaped outer envelope. It does not subtract holes or
    distinguish disconnected contours, and it never scales an area to a target.
    """
    q=np.unique(np.asarray(xy,dtype=float),axis=0)
    if len(q)<3:return q
    center=q.mean(axis=0);delta=q-center
    radius2=np.sum(delta*delta,axis=1)
    angles=np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi)
    sectors=np.minimum((angles/(2*np.pi)*bins).astype(np.int64),bins-1)
    # Sector primary, decreasing radius secondary; use an actual measured point.
    order=np.lexsort((-radius2,sectors))
    _,first=np.unique(sectors[order],return_index=True)
    selected=order[first]
    return q[selected[np.argsort(angles[selected],kind='stable')]]

def ordered_polygon_area(contour):
    if len(contour)<3:return 0.
    # Translate first to avoid cancellation for large world coordinates.
    q=contour-contour.mean(axis=0);other=np.roll(q,-1,axis=0)
    return float(abs(np.sum(q[:,0]*other[:,1]-q[:,1]*other[:,0],dtype=np.float64))*.5)

def calculate_part_previous(points):
    local,transform=pca_transform(points);z=local[:,2]
    positions=slice_positions(float(z.min()),float(z.max()),THICKNESS)
    order=np.argsort(z,kind='stable');sorted_z=z[order]
    layers=[];raw_list=[];contour_list=[];index_list=[]
    for i,position in enumerate(positions):
        top=i==len(positions)-1;bottom=i==0
        width=TOP_BAND_WIDTH if top else D_SHORT
        def take(half):
            low=position-half;high=position if top else position+half
            start=np.searchsorted(sorted_z,low,side='left')
            end=np.searchsorted(sorted_z,high,side='right' if top else 'left')
            return np.sort(order[start:end])
        ids=take(width);flags=[]
        if AREA_METHOD=='radial_outer' and EXPAND_SPARSE_INTERIOR and not top and not bottom:
            limit=max(width,THICKNESS*.5)
            while len(ids)<MIN_SLICE_POINTS and width<limit:
                width=min(limit,width*2);ids=take(width)
            if width>D_SHORT:flags.append('interior_band_expanded')
        xy=local[ids,:2].copy();contour=xy;radius=None;boundary={}
        endpoint=i<END_LAYERS or i>=len(positions)-END_LAYERS
        if not len(xy):flags.append('empty_layer')
        if AREA_METHOD=='legacy_polar':
            mode='raw_projection'
            if endpoint and len(xy)>=MIN_POINTS_ALPHA:
                mode='alpha_end'
                try:
                    radius=alpha_radius(xy,RADIUS_VALUE);contour,boundary=alpha_boundary(xy,radius)
                    if not len(contour):flags.append('alpha_empty')
                    if boundary.get('boundary_components',0)>1:flags.append('alpha_multiple_boundaries_or_holes')
                    if boundary.get('non_cycle'):flags.append('alpha_non_cycle_boundary')
                except (ValueError,QhullError,FloatingPointError) as error:
                    contour=np.empty((0,2));flags.append('alpha_failed:'+type(error).__name__)
            area=polar_fan_area(contour)
            if len(contour)<6:flags.append('area_zero_fewer_than_6_points')
        else:
            mode='radial_outer';contour=radial_outer_contour(xy,ANGULAR_BINS)
            # Three distinct noncollinear vertices define a polygon; do not
            # discard a valid small end section just because it has <6 points.
            area=ordered_polygon_area(contour)
            if len(xy)<MIN_SLICE_POINTS:flags.append('sparse_section')
            if len(contour)<3:flags.append('area_zero_fewer_than_3_outer_points')
            if len(contour)>=3 and area>0:
                center=np.unique(xy,axis=0).mean(axis=0);d=contour-center
                a=np.sort(np.mod(np.arctan2(d[:,1],d[:,0]),2*np.pi))
                if np.max(np.diff(np.r_[a,a[0]+2*np.pi]))>np.deg2rad(90):flags.append('outer_envelope_has_large_angular_gap')
        flags+=contour_diagnostics(contour,area)
        if area==0 and len(contour)>=3:flags.append('zero_or_degenerate_area')
        layers.append({'layer':i+1,'s_m':float(position),
            'world_plane_d':float(np.dot(transform['center'],transform['normal'])+position),
            'raw_point_count':len(xy),'contour_point_count':len(contour),'is_end_layer':endpoint,'is_actual_top':top,
            'method':mode,'alpha_radius_m':radius,'area_m2':area,
            'raw_polar_fan_area_diagnostic_m2':polar_fan_area(xy),
            'band_width_parameter_m':float(width),'flags':flags})
        raw_list.append(xy);contour_list.append(contour);index_list.append(ids)
    areas=np.array([r['area_m2'] for r in layers]);volume,contributions=integrate(positions,areas)
    for i,row in enumerate(layers):
        row['interval_to_next_m']=float(positions[i+1]-positions[i]) if i+1<len(layers) else 0.
        row['interval_volume_m3']=float(contributions[i]) if i<len(contributions) else 0.
    warnings=Counter(flag for row in layers for flag in row['flags'])
    nonzero_intervals=int(np.sum(np.diff(positions)>0))
    if nonzero_intervals<4:warnings['few_integration_intervals']=1
    values=transform['pca_eigenvalues_m2']
    if values[0]/max(values[1],1e-20)<1.2:warnings['principal_axis_not_unique']=1
    if positions[-1]==positions[0]:warnings['zero_axial_extent']=1
    return {'transform':transform,'positions':positions,'layers':layers,'raw':raw_list,'contours':contour_list,
        'source_indices':index_list,'volume_m3':volume,'warnings':dict(warnings),'nonzero_intervals':nonzero_intervals,
        'area_method':AREA_METHOD}

def surface_sampling_distance(points):
    ids=np.linspace(0,len(points)-1,min(2048,len(points)),dtype=int)
    d=cKDTree(points).query(points[ids],k=min(4,len(points)))[0]
    positive=d[:,1:][d[:,1:]>1e-12]
    return float(np.median(positive)) if len(positive) else D_SHORT


def section_components(xy,sampling):
    if len(xy)<3:return [np.arange(len(xy))],0.
    unique,inverse=np.unique(xy,axis=0,return_inverse=True)
    if len(unique)<3:return [np.arange(len(xy))],0.
    distances,nn=cKDTree(unique).query(unique,k=min(13,len(unique)))
    nearest=distances[:,1];nearest=nearest[nearest>1e-12]
    projected=float(np.quantile(nearest,.95)) if len(nearest) else sampling
    radius=COMPONENT_GAP_M or max(COMPONENT_GAP_FACTOR*projected,3*sampling)
    row=np.repeat(np.arange(len(unique)),nn.shape[1]-1);col=nn[:,1:].ravel()
    keep=distances[:,1:].ravel()<=radius
    g=coo_matrix((np.ones(keep.sum()),(row[keep],col[keep])),shape=(len(unique),len(unique))).tocsr()
    _,cc=connected_components(g.maximum(g.T),directed=False)
    labels=cc[inverse]
    return [np.flatnonzero(labels==i) for i in np.unique(labels)],float(radius)


def fit_radial_contour(xy,dz,half_width,sampling):
    contour=radial_outer_contour(xy,ANGULAR_BINS)
    if len(contour)<3:return contour,{'fitted_vertices':0,'fallback_vertices':len(contour)}
    center=np.unique(xy,axis=0).mean(axis=0);delta=xy-center
    radius=np.linalg.norm(delta,axis=1);angle=np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi)
    sector=np.minimum((angle/(2*np.pi)*ANGULAR_BINS).astype(int),ANGULAR_BINS-1)
    groups={i:np.flatnonzero(sector==i) for i in np.unique(sector)}
    corrected=contour.copy();fitted=0;rejected=Counter();bin_width=2*np.pi/ANGULAR_BINS
    for i,vertex in enumerate(contour):
        vector=vertex-center;outer_radius=np.linalg.norm(vector)
        if outer_radius<1e-12:rejected['zero_radius']+=1;continue
        theta=float(np.mod(np.arctan2(vector[1],vector[0]),2*np.pi));key=min(int(theta/bin_width),ANGULAR_BINS-1)
        ids=np.concatenate([groups.get((key+j)%ANGULAR_BINS,np.empty(0,dtype=int))
            for j in range(-FIT_NEIGHBOR_BINS,FIT_NEIGHBOR_BINS+1)])
        if len(ids)<FIT_MIN_POINTS:rejected['few_fit_points']+=1;continue
        z=dz[ids];theta_delta=np.arctan2(np.sin(angle[ids]-theta),np.cos(angle[ids]-theta))
        tolerance=max(half_width*1e-6,1e-12)
        if not (np.any(z < -tolerance) and np.any(z > tolerance)):
            rejected['not_bracketed_by_both_sides']+=1;continue
        X=np.column_stack((np.ones(len(ids)),z/max(half_width,1e-12),theta_delta/bin_width))
        weight=np.exp(-(z/max(half_width,1e-12))**2-(theta_delta/((FIT_NEIGHBOR_BINS+1)*bin_width))**2)
        WX=X*np.sqrt(weight)[:,None]
        if np.linalg.cond(WX)>1e6:rejected['ill_conditioned_fit']+=1;continue
        coefficients,_,rank,_=np.linalg.lstsq(WX,radius[ids]*np.sqrt(weight),rcond=None)
        if rank<3:rejected['rank_deficient_fit']+=1;continue
        residual=np.sqrt(np.average((X@coefficients-radius[ids])**2,weights=weight))
        limit=max(2*sampling,FIT_MAX_REL_RESIDUAL*float(np.median(radius[ids])))
        if residual>limit:rejected['large_fit_residual']+=1;continue
        estimate=float(coefficients[0])
        if not np.isfinite(estimate) or estimate<=0:rejected['invalid_fit_radius']+=1;continue
        # Interpolate only: stay within observed radii; no empirical volume scale.
        estimate=float(np.clip(estimate,radius[ids].min(),radius[ids].max()))
        corrected[i]=center+estimate*vector/outer_radius;fitted+=1
    return corrected,{'fitted_vertices':fitted,'fallback_vertices':len(contour)-fitted,
        'fallback_reasons':dict(rejected)}


def points_inside_loop(points,polygon):
    inside=np.zeros(len(points),dtype=bool);x=points[:,0];y=points[:,1]
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        if abs(b[1]-a[1])<1e-15:continue
        cross=((a[1]>y)!=(b[1]>y))&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
        inside^=cross
    return inside


def component_section_area_unchecked(xy,dz,half_width,sampling):
    groups,gap=section_components(xy,sampling);loops=[];original_loops=[];metadata=[];flags=[]
    tiny=0
    for ids in groups:
        q=xy[ids]
        if len(np.unique(q,axis=0))<3:tiny+=len(ids);continue
        original=radial_outer_contour(q,ANGULAR_BINS)
        corrected,fit=fit_radial_contour(q,dz[ids],half_width,sampling)
        area=ordered_polygon_area(corrected)
        if area<=1e-20:tiny+=len(ids);continue
        loops.append(corrected);original_loops.append(original)
        metadata.append({'raw_points':len(ids),'area_before_nesting_m2':area,**fit})
        if len(q)<MIN_SLICE_POINTS:flags.append('small_component')
        center=np.unique(q,axis=0).mean(axis=0);v=corrected-center
        a=np.sort(np.mod(np.arctan2(v[:,1],v[:,0]),2*np.pi))
        gap_angle=float(np.max(np.diff(np.r_[a,a[0]+2*np.pi])))
        metadata[-1]['closed_support']=bool(gap_angle<=np.pi/2 and len(q)>=MIN_SLICE_POINTS)
        if gap_angle>np.pi/2:flags.append('component_open_or_large_angular_gap')
    if tiny:flags.append('unresolved_tiny_or_degenerate_components')
    if len(loops)>1:flags.append('multiple_component_loops')
    areas=np.array([ordered_polygon_area(p) for p in loops]);signs=[]
    for i,p in enumerate(loops):
        depth=0
        for j,outer in enumerate(loops):
            if areas[j]<=areas[i] or i==j:continue
            if np.any(p.min(axis=0)<outer.min(axis=0)) or np.any(p.max(axis=0)>outer.max(axis=0)):continue
            containment=points_inside_loop(p,outer)
            if containment.all():
                if metadata[i]['closed_support'] and metadata[j]['closed_support']:depth+=1
                else:flags.append('ambiguous_nested_open_component')
            elif containment.any():flags.append('ambiguous_overlapping_component_envelopes')
        signs.append(-1 if depth%2 else 1);metadata[i]['nesting_depth']=depth;metadata[i]['sign']=signs[-1]
    if any(s<0 for s in signs):flags.append('nested_loop_hole_assumption')
    total=float(math.fsum(float(a)*s for a,s in zip(areas,signs)))
    before=float(math.fsum(ordered_polygon_area(p)*s for p,s in zip(original_loops,signs)))
    if total<0:flags.append('invalid_negative_nested_area');total=0.
    if not loops:flags.append('no_resolved_component_area')
    info={'component_count':len(groups),'resolved_loops':len(loops),'negative_loops':sum(s<0 for s in signs),
        'component_gap_m':gap,'unresolved_points':tiny,
        'component_area_before_fit_m2':before,'area_fit_delta_m2':total-before,
        'fitted_vertices':sum(r['fitted_vertices'] for r in metadata),
        'fallback_vertices':sum(r['fallback_vertices'] for r in metadata),'loop_metadata':metadata}
    return total,loops,signs,info,list(dict.fromkeys(flags))


def calculate_part(points):
    if AREA_METHOD!='component_radial_fit':return calculate_part_previous(points)
    local,transform=pca_transform(points);z=local[:,2];sampling=surface_sampling_distance(points)
    positions=slice_positions(float(z.min()),float(z.max()),THICKNESS)
    order=np.argsort(z,kind='stable');sorted_z=z[order]
    layers=[];raw_list=[];contours=[];indices=[];all_loops=[];all_signs=[]
    for i,position in enumerate(positions):
        top=i==len(positions)-1;width=TOP_BAND_WIDTH if top else D_SHORT
        def take(w):
            low=position-w;high=position if top else position+w
            a=np.searchsorted(sorted_z,low,side='left');b=np.searchsorted(sorted_z,high,side='right' if top else 'left')
            return np.sort(order[a:b])
        ids=take(width);flags=[]
        if ALLOW_COMPONENT_BAND_EXPANSION and i>0 and not top:
            limit=max(width,.5*THICKNESS)
            while len(ids)<MIN_SLICE_POINTS and width<limit:width=min(limit,width*2);ids=take(width)
            if width>D_SHORT:flags.append('interior_band_expanded')
        xy=local[ids,:2].copy();dz=z[ids]-position
        area,loops,signs,info,section_flags=component_section_area(xy,dz,width,sampling)
        flags+=section_flags
        if len(xy)<MIN_SLICE_POINTS:flags.append('sparse_section')
        if not len(xy):flags.append('empty_layer')
        global_contour=radial_outer_contour(xy,ANGULAR_BINS)
        baseline_area=ordered_polygon_area(global_contour)
        layer={'layer':i+1,'s_m':float(position),
            'world_plane_d':float(np.dot(transform['center'],transform['normal'])+position),
            'raw_point_count':len(xy),'contour_point_count':sum(len(p) for p in loops),
            'is_end_layer':i<END_LAYERS or i>=len(positions)-END_LAYERS,'is_actual_top':top,
            'method':AREA_METHOD,'alpha_radius_m':None,'area_m2':area,
            'raw_polar_fan_area_diagnostic_m2':polar_fan_area(xy),
            'global_outer_area_diagnostic_m2':baseline_area,
            'band_width_parameter_m':float(width),'flags':list(dict.fromkeys(flags)),**info}
        layers.append(layer);raw_list.append(xy);indices.append(ids);all_loops.append(loops);all_signs.append(signs)
        contours.append(np.concatenate(loops) if loops else np.empty((0,2)))
    areas=np.array([row['area_m2'] for row in layers]);volume,contributions=integrate(positions,areas)
    baseline=np.array([row['global_outer_area_diagnostic_m2'] for row in layers])
    baseline_volume,baseline_intervals=integrate(positions,baseline)
    candidate_volume,_=integrate(positions,[r['candidate_component_area_m2'] for r in layers])
    for i,row in enumerate(layers):
        row['interval_to_next_m']=float(positions[i+1]-positions[i]) if i<len(contributions) else 0.
        row['interval_volume_m3']=float(contributions[i]) if i<len(contributions) else 0.
        row['interval_global_outer_diagnostic_m3']=float(baseline_intervals[i]) if i<len(contributions) else 0.
        row['interval_delta_to_global_outer_m3']=row['interval_volume_m3']-row['interval_global_outer_diagnostic_m3']
    warnings=dict(Counter(flag for row in layers for flag in row['flags']))
    count=int(np.sum(np.diff(positions)>0))
    if count<4:warnings['few_integration_intervals']=1
    values=transform['pca_eigenvalues_m2']
    if values[0]/max(values[1],1e-20)<1.2:warnings['principal_axis_not_unique']=1
    return {'transform':transform,'positions':positions,'layers':layers,'raw':raw_list,'contours':contours,
        'contour_loops':all_loops,'loop_signs':all_signs,'source_indices':indices,'volume_m3':volume,
        'warnings':warnings,'nonzero_intervals':count,'area_method':AREA_METHOD,
        'surface_sampling_distance_m':sampling,
        'area_route_counts':dict(Counter(r['area_route'] for r in layers)),
        'candidate_unguarded_component_volume_m3':candidate_volume,
        'guard_recovered_volume_m3':volume-candidate_volume,
        'diagnostic_global_outer_volume_m3':baseline_volume,
        'diagnostic_note':'同一批取点上的全局外包络仅用于定位方法差异，不是旧程序完整重跑结果或参考真值。'}


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def pack_arrays(items,width=None):
    offsets=np.r_[0,np.cumsum([len(x) for x in items])].astype(np.int64)
    empty=np.empty((0,width)) if width else np.empty(0,dtype=np.int64)
    return np.concatenate(items) if offsets[-1] else empty,offsets

def representative_indices(count):
    return np.unique(np.rint(np.linspace(0,count-1,min(REPRESENTATIVE_SLICES,count))).astype(int))

def save_part(folder,entry,points,result):
    folder.mkdir()
    profile=[]
    for row in result['layers']:
        profile.append({**{k:v for k,v in row.items() if k!='loop_metadata'},'flags':'；'.join(row['flags'])})
    write_csv(folder/'逐层面积.csv',profile)
    info={'region':entry['region_name'],'label':entry['label'],'parent_label':entry['parent_label'],'point_count':len(points),
        'source_pcd':entry['source_pcd'],'source_sha256':entry['source_sha256'],
        'source_index_basis':'original_input_pcd_zero_based',
        'volume_m3':result['volume_m3'],'volume_display_m3':f"{result['volume_m3']:.5f}",
        'transform':result['transform'],'warnings':result['warnings'],'slice_count':len(profile),
        'nonzero_intervals':result['nonzero_intervals'],'layers':result['layers'],
        'area_method':AREA_METHOD,'angular_bins':ANGULAR_BINS,
        'surface_sampling_distance_m':result.get('surface_sampling_distance_m'),
        'area_route_counts':result.get('area_route_counts',{}),
        'candidate_unguarded_component_volume_m3':result.get('candidate_unguarded_component_volume_m3'),
        'guard_recovered_volume_m3':result.get('guard_recovered_volume_m3'),
        'diagnostic_global_outer_volume_m3':result.get('diagnostic_global_outer_volume_m3'),
        'diagnostic_note':result.get('diagnostic_note'),
        'alpha_implementation':'SciPy 2D Delaunay circumradius <= alpha; not bitwise PCL-compatible'}
    (folder/'部件计算记录.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    if SAVE_ALL_SLICES:
        raw,raw_offsets=pack_arrays(result['raw'],2);contour,contour_offsets=pack_arrays(result['contours'],2)
        indices,index_offsets=pack_arrays(result['source_indices'])
        loop_layers=result.get('contour_loops',[[p] for p in result['contours']])
        flat_loops=[p for loops in loop_layers for p in loops]
        loop_xy,loop_offsets=pack_arrays(flat_loops,2)
        layer_loop_offsets=np.r_[0,np.cumsum([len(p) for p in loop_layers])].astype(np.int64)
        signs=np.array([s for layer in result.get('loop_signs',[[1] for _ in result['contours']]) for s in layer],dtype=np.int8)
        np.savez_compressed(folder/'切片数据.npz',positions_m=result['positions'],raw_xy_m=raw,raw_offsets=raw_offsets,
            contour_xy_m=contour,contour_offsets=contour_offsets,loop_xy_m=loop_xy,loop_offsets=loop_offsets,layer_loop_offsets=layer_loop_offsets,loop_signs=signs,source_indices=indices,index_offsets=index_offsets,
            source_index_basis=np.array('original_input_pcd_zero_based'),source_pcd=np.array(entry['source_pcd']),source_sha256=np.array(entry['source_sha256']),
            local_to_world=np.asarray(result['transform']['local_to_world']),
            world_to_local=np.asarray(result['transform']['world_to_local']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4));ax.plot(result['positions'],[r['area_m2'] for r in result['layers']],'.-')
    if 'diagnostic_global_outer_volume_m3' in result:
        ax.plot(result['positions'],[r['global_outer_area_diagnostic_m2'] for r in result['layers']],'--',alpha=.6,label='Global envelope diagnostic');ax.legend()
    ax.set_xlabel('Local Z / m');ax.set_ylabel('Area / m²');ax.set_title('Slice area ('+AREA_METHOD+')');ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(folder/'截面积曲线.png',dpi=130);plt.close(fig)
    selected=representative_indices(len(result['layers']))
    fig,axes=plt.subplots(1,len(selected),figsize=(4*len(selected),4),squeeze=False)
    for ax,index in zip(axes[0],selected):
        xy=result['raw'][index];contour=result['contours'][index]
        if len(xy):ax.scatter(*xy.T,s=.5,color='.7',label='Projected points')
        loops=result.get('contour_loops',[[p] for p in result['contours']])[index]
        signs=result.get('loop_signs',[[1] for _ in result['contours']])[index]
        for contour,sign in zip(loops,signs):
            if len(contour)<3:continue
            if AREA_METHOD=='legacy_polar':
                center=contour.mean(axis=0);delta=contour-center
                contour=contour[np.argsort(np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi),kind='stable')]
            p=np.r_[contour,contour[:1]]
            ax.plot(*p.T,color='blue' if sign<0 else 'red',linestyle='--' if sign<0 else '-',linewidth=.7)
        ax.set_aspect('equal');ax.set_title(f"Layer {index+1}\nA={result['layers'][index]['area_m2']:.5f} m²");ax.set_xlabel('u / m');ax.set_ylabel('v / m')
    fig.tight_layout();fig.savefig(folder/'代表截面.png',dpi=125);plt.close(fig)
    fig=plt.figure(figsize=(8,7));ax=fig.add_subplot(111,projection='3d')
    q=points[np.linspace(0,len(points)-1,min(20000,len(points)),dtype=int)];ax.scatter(*q.T,s=.3,c='.65')
    transform=result['transform'];center=np.array(transform['center']);normal=np.array(transform['normal']);scale=np.linalg.norm(np.ptp(points,axis=0))*.45
    line=np.array([center-scale*normal,center+scale*normal]);ax.plot(*line.T,c='red',label='Longest principal axis')
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    frame=np.array(transform['frame_columns_uvn'])
    for index in selected:
        xy=result['raw'][index]
        if not len(xy):continue
        lo,hi=xy.min(axis=0),xy.max(axis=0);z=result['positions'][index]
        local=np.array([[lo[0],lo[1],z],[lo[0],hi[1],z],[hi[0],hi[1],z],[hi[0],lo[1],z]])
        vertices=local@frame.T+center;ax.add_collection3d(Poly3DCollection([vertices],facecolors='cyan',edgecolors='teal',alpha=.12))
    ax.set_box_aspect(np.maximum(np.ptp(points,axis=0),1e-5));ax.legend();ax.set_title('Principal axis and representative planes / m')
    fig.tight_layout();fig.savefig(folder/'主轴与代表切面.png',dpi=130);plt.close(fig)
    if 'diagnostic_global_outer_volume_m3' in result:
        ranked=sorted(result['layers'],key=lambda r:abs(r['interval_delta_to_global_outer_m3']),reverse=True)
        write_csv(folder/'面积修正贡献排序.csv',[{k:r[k] for k in ['layer','s_m','area_m2','global_outer_area_diagnostic_m2','component_area_before_fit_m2','resolved_loops','fitted_vertices','fallback_vertices','interval_volume_m3','interval_delta_to_global_outer_m3','area_route','guard_reason','candidate_component_area_m2','global_recovery_area_delta_m2']} for r in ranked])


def line_geometry(points,edges,color):
    geometry=o3d.geometry.LineSet();geometry.points=o3d.utility.Vector3dVector(points)
    geometry.lines=o3d.utility.Vector2iVector(edges);geometry.paint_uniform_color(color);return geometry

def scene_geometries(points,result,axes=True,planes=True):
    geometries=[];cloud=o3d.geometry.PointCloud()
    cloud.points=o3d.utility.Vector3dVector(points[np.linspace(0,len(points)-1,min(VIEW_MAX_POINTS,len(points)),dtype=int)])
    cloud.paint_uniform_color([.65,.65,.65]);geometries.append(cloud)
    center=np.array(result['transform']['center']);normal=np.array(result['transform']['normal']);frame=np.array(result['transform']['frame_columns_uvn'])
    if axes:
        scale=np.linalg.norm(np.ptp(points,axis=0))*.45
        geometries.append(line_geometry(np.array([center-scale*normal,center+scale*normal]),[[0,1]],[.95,.1,.1]))
    if planes:
        for index in representative_indices(len(result['layers'])):
            xy=result['raw'][index];z=result['positions'][index]
            if not len(xy):continue
            lo,hi=xy.min(axis=0),xy.max(axis=0)
            box=np.array([[lo[0],lo[1],z],[lo[0],hi[1],z],[hi[0],hi[1],z],[hi[0],lo[1],z]])@frame.T+center
            geometries.append(line_geometry(box,[[0,1],[1,2],[2,3],[3,0]],[0,.65,.7]))
            projected=o3d.geometry.PointCloud();stride=max(1,len(xy)//8000)
            local=np.column_stack((xy[::stride],np.full(len(xy[::stride]),z)))
            projected.points=o3d.utility.Vector3dVector(local@frame.T+center);projected.paint_uniform_color([1.,.45,.1]);geometries.append(projected)
    if planes and 'contour_loops' in result:
        for index in representative_indices(len(result['layers'])):
            z=result['positions'][index]
            for contour,sign in zip(result['contour_loops'][index],result['loop_signs'][index]):
                if len(contour)<3:continue
                local=np.column_stack((contour,np.full(len(contour),z)))
                world=local@frame.T+center
                edges=np.column_stack((np.arange(len(contour)),np.roll(np.arange(len(contour)),-1)))
                geometries.append(line_geometry(world,edges,[.15,.2,.95] if sign<0 else [.95,.1,.1]))
    return geometries

def show_results(parts):
    state={'i':0,'axes':True,'planes':True};vis=o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window_name='最长主轴切片体积 | N下一部件 P上一部件 A主轴 C切面',width=1400,height=900):raise RuntimeError('无法打开Open3D窗口；可关闭OPEN_VIEWER查看保存图片')
    def refresh(reset=True):
        part=parts[state['i']];vis.clear_geometries()
        geometries=scene_geometries(part['points'],part['result'],state['axes'],state['planes'])
        for index,g in enumerate(geometries):vis.add_geometry(g,reset_bounding_box=reset and index==0)
        option=vis.get_render_option();option.background_color=np.ones(3);option.point_size=POINT_SIZE
        print(f"当前 {state['i']+1}/{len(parts)}：{part['entry']['file']}，体积={part['result']['volume_m3']:.5f} m³",flush=True)
        if reset:vis.reset_view_point(True)
        return False
    def move(step):
        def callback(_):state['i']=(state['i']+step)%len(parts);return refresh()
        return callback
    def toggle(key):
        def callback(_):state[key]=not state[key];return refresh(False)
        return callback
    vis.register_key_callback(ord('N'),move(1));vis.register_key_callback(ord('P'),move(-1))
    vis.register_key_callback(ord('A'),toggle('axes'));vis.register_key_callback(ord('C'),toggle('planes'))
    try:refresh();vis.run()
    finally:vis.destroy_window()

def validate_parameters():
    if not np.isfinite([THICKNESS,D_SHORT,RADIUS_VALUE,TOP_BAND_WIDTH]).all() or min(THICKNESS,D_SHORT,RADIUS_VALUE,TOP_BAND_WIDTH)<=0:raise ValueError('步长、半宽、半径系数、顶层宽度必须为有限正数')
    if AREA_METHOD not in ('component_radial_fit','radial_outer','legacy_polar') or not isinstance(ANGULAR_BINS,int) or ANGULAR_BINS<12:raise ValueError('面积模式或角度分箱数量无效')
    if not isinstance(MIN_SLICE_POINTS,int) or MIN_SLICE_POINTS<3:raise ValueError('切片最低点数必须至少为3')
    if not isinstance(END_LAYERS,int) or END_LAYERS<0 or not isinstance(MIN_POINTS_ALPHA,int) or MIN_POINTS_ALPHA<3:raise ValueError('端层数或α点数阈值无效')
    if not isinstance(GUARD_OPEN_COMPONENTS,bool) or not np.isfinite(MAX_UNRESOLVED_POINT_FRACTION) or not 0<=MAX_UNRESOLVED_POINT_FRACTION<=1:raise ValueError('开放弧保护参数无效')
    if not np.isfinite([COMPONENT_GAP_M,COMPONENT_GAP_FACTOR,FIT_MAX_REL_RESIDUAL]).all() or COMPONENT_GAP_M<0 or COMPONENT_GAP_FACTOR<=0 or FIT_MAX_REL_RESIDUAL<=0:raise ValueError('截面连通或拟合参数无效')
    if not isinstance(FIT_NEIGHBOR_BINS,int) or FIT_NEIGHBOR_BINS<0 or not isinstance(FIT_MIN_POINTS,int) or FIT_MIN_POINTS<3:raise ValueError('拟合邻域或最低点数无效')
    if REPRESENTATIVE_SLICES<1 or VIEW_MAX_POINTS<1:raise ValueError('显示数量必须大于0')

def validate_segmentation_parameters():
    positive=[WORKING_VOXEL,DETAIL_VOXEL,CORE_FACTOR]
    if not np.isfinite(positive).all() or min(positive)<=0:raise ValueError('分割体素和主体系数必须为有限正数')
    if not np.isfinite([MIN_REGION_FRACTION,ROOT_SAFETY_MARGIN_M,RECURSIVE_MIN_LENGTH_M]).all():raise ValueError('分割参数必须有限')
    if not 0<MIN_REGION_FRACTION<1 or ROOT_SAFETY_MARGIN_M<0 or RECURSIVE_MIN_LENGTH_M<=0:raise ValueError('分区比例、根部退让量或分支长度无效')
    if not isinstance(RECURSIVE_MAX_DEPTH,int) or RECURSIVE_MAX_DEPTH<0:raise ValueError('递归深度必须是非负整数')
    if not isinstance(ENABLE_SURFACE_CLOSURE_GATE,bool):raise ValueError('表面闭合性检查开关必须是布尔值')
    if not np.isfinite(SURFACE_CLOSURE_VOXEL) or SURFACE_CLOSURE_VOXEL<=0:raise ValueError('表面闭合性检查体素必须为有限正数')
    if not np.isfinite(SURFACE_CLOSURE_MAX_RESULTANT) or not 0<SURFACE_CLOSURE_MAX_RESULTANT<1:raise ValueError('表面闭合性阈值必须在(0,1)内')
    if not isinstance(SURFACE_CLOSURE_KNN,int) or SURFACE_CLOSURE_KNN<5:raise ValueError('表面闭合性KNN必须是不小于5的整数')
    if not isinstance(SURFACE_CLOSURE_MIN_POINTS,int) or SURFACE_CLOSURE_MIN_POINTS<100:raise ValueError('表面闭合性最少点数必须是不小于100的整数')


def prepare_volume_output(source,requested=None):
    """Only empty the fixed Volume directory; never remove its root or follow links."""
    import os
    if not _VOLUME_LOCK_HELD:raise RuntimeError('清理Volume必须通过持锁的run入口。')
    expected=Path(_VOLUME_DIRECTORY).absolute()
    output=Path(OUTPUT_FOLDER if requested is None else requested).absolute()
    key=lambda p:os.path.normcase(os.path.normpath(str(p)))
    if key(output)!=key(expected) or key(output.resolve())!=key(expected):
        raise ValueError('结果只能写入固定Volume目录，不能通过链接重定向；不会清理其他目录。')
    resolved_source=Path(source).resolve()
    if resolved_source==output or output in resolved_source.parents:
        raise ValueError('原始点云不能放在即将清空的Volume目录内。')
    if output.exists() and not output.is_dir():raise ValueError('Volume路径不是文件夹。')
    output.mkdir(parents=True,exist_ok=True)
    children=list(output.iterdir())
    for child in children:
        linked=child.is_symlink() or (hasattr(child,'is_junction') and child.is_junction())
        if not linked and output not in child.resolve().parents:raise ValueError('拒绝越界清理结果。')
    for child in children:
        if child.is_symlink():child.unlink()
        elif hasattr(child,'is_junction') and child.is_junction():child.rmdir()
        elif child.is_dir():shutil.rmtree(child)  # Python3.12 on Windows does not traverse junction targets.
        else:child.unlink()
    return output


def surface_closure_metrics(points):
    """Admission check: does the cloud look like a closed surface?

    A closed surface has near-isotropic outward normals, so ||mean(n)|| is small.
    A one-sided (half) surface leaves a directional bias and the value rises.
    This is a fast admission check, not a topology proof.
    """
    started=time.perf_counter()
    pcd=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points,dtype=np.float64)))
    down=pcd.voxel_down_sample(SURFACE_CLOSURE_VOXEL)
    used=len(down.points)
    metrics={'voxel_m':float(SURFACE_CLOSURE_VOXEL),'knn':int(SURFACE_CLOSURE_KNN),
        'points_used':int(used),'normal_resultant':None,'passed':False,'reason':None,
        'oriented':False,'axis_fractions':None}
    if used<SURFACE_CLOSURE_MIN_POINTS:
        metrics['reason']='too_few_points';metrics['elapsed_s']=time.perf_counter()-started
        return metrics
    k=min(int(SURFACE_CLOSURE_KNN),used-1)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=k))
    try:
        down.orient_normals_consistent_tangent_plane(k)
        metrics['oriented']=True
    except Exception as error:
        metrics['reason']='normal_orientation_failed:'+type(error).__name__
        metrics['elapsed_s']=time.perf_counter()-started
        return metrics
    normals=np.asarray(down.normals)
    if normals.shape!=(used,3) or not np.isfinite(normals).all():
        metrics['reason']='invalid_normals';metrics['elapsed_s']=time.perf_counter()-started
        return metrics
    resultant=float(np.linalg.norm(normals.mean(axis=0)))
    dominant=np.argmax(np.abs(normals),axis=1)
    signs=np.sign(normals[np.arange(used),dominant])
    bins=dominant*2+(signs>0)
    metrics['axis_fractions']=[float(x) for x in np.bincount(bins,minlength=6)/used]
    metrics['normal_resultant']=resultant
    metrics['passed']=bool(resultant<=SURFACE_CLOSURE_MAX_RESULTANT)
    metrics['reason']='ok' if metrics['passed'] else 'normal_resultant_above_threshold'
    metrics['elapsed_s']=time.perf_counter()-started
    return metrics


def segment_in_memory(points):
    started=time.perf_counter()
    closure=None
    if ENABLE_SURFACE_CLOSURE_GATE:
        closure=surface_closure_metrics(points)
        print('0/3 表面闭合性检查：R=%.4f（阈值 %.4f），%s' % (
            closure['normal_resultant'] if closure['normal_resultant'] is not None else float('nan'),
            SURFACE_CLOSURE_MAX_RESULTANT,
            '通过' if closure['passed'] else '拒绝'),flush=True)
        if not closure['passed']:
            raise SurfaceClosureError(closure)
    print('1/3 内存分割：主体与分支候选……',flush=True)
    rough,skeleton,_=segment_body_appendages(points,WORKING_VOXEL,CORE_FACTOR,MIN_REGION_FRACTION)
    _,planes=refine_connections(points,rough,skeleton,WORKING_VOXEL,0.,0.,
        ROOT_AREA_GROWTH_LIMIT,ROOT_MAX_CORE_GROWTH,0.)
    detail=min(DETAIL_VOXEL,WORKING_VOXEL)
    working,graph,small,events,reviews=adaptive_partition(points,rough,planes,detail,
        ROOT_SAFETY_MARGIN_M,RECURSIVE_MIN_LENGTH_M,RECURSIVE_MAX_DEPTH,
        MIN_REGION_FRACTION,ENABLE_SECTION_ROOT_SEARCH)
    labels=replay_partition(points,working,events)
    if len(labels)!=len(points) or not np.issubdtype(labels.dtype,np.integer) or np.any(labels<0):
        raise RuntimeError('分割标签未完整覆盖原始点云，停止体积计算。')
    diagnostics=[]
    for ident in np.unique(small):
        idx=np.flatnonzero(small==ident);subgraph=graph[idx][:,idx]
        components=connected_components(subgraph,directed=False)[0];remaining=None
        if components==1 and len(idx)>40:
            q=working[idx];seed=int(np.argmin(np.linalg.norm(q-q.mean(axis=0),axis=1)))
            field=dijkstra(subgraph,directed=False,indices=seed)
            remaining=len(persistent_tips(subgraph,field,max(RECURSIVE_MIN_LENGTH_M,6*detail)))
        needs_review=bool(ident==0 or components!=1 or (remaining is not None and remaining>0)
            or any(r.get('label')==ident and (r.get('reason')!='candidate_pass'
                or (not r.get('accepted') and bool(r.get('rejections')))) for r in reviews))
        diagnostics.append({'label':int(ident),'surface_components':int(components),
            'persistent_branches_remaining':remaining,'needs_review':needs_review})
    counts={str(int(i)):int(np.sum(labels==i)) for i in np.unique(labels)}
    summary={'algorithm_revision':'local-scale-cut-lineage-v4 / in-memory',
        'point_count':len(points),'working_points':len(working),'region_count':len(counts),'label_counts':counts,
        'primary_splits':sum(e['stage']=='primary' for e in events),
        'recursive_splits':sum(e['stage']=='recursive' for e in events),
        'diagnostics':diagnostics,'review_reason_counts':dict(Counter(r['reason'] for r in reviews)),
        'elapsed_seconds':time.perf_counter()-started,
        'parameters':{'working_voxel':WORKING_VOXEL,'detail_voxel':detail,'core_factor':CORE_FACTOR,
            'minimum_region_fraction':MIN_REGION_FRACTION,'minimum_branch_length':RECURSIVE_MIN_LENGTH_M,
            'maximum_depth':RECURSIVE_MAX_DEPTH,'root_safety_margin_m':ROOT_SAFETY_MARGIN_M,
            'section_root_search':ENABLE_SECTION_ROOT_SEARCH,
            'surface_closure_gate':ENABLE_SURFACE_CLOSURE_GATE,
            'surface_closure_voxel':SURFACE_CLOSURE_VOXEL,
            'surface_closure_max_resultant':SURFACE_CLOSURE_MAX_RESULTANT},
        'surface_closure':closure,
        'coordinates_preserved':True,'intermediate_segmentation_files_saved':False}
    # Replay is complete. Drop support-index arrays now; naming and final
    # analytical records only need public cut metadata.
    event_summaries=[{k:v for k,v in e.items() if not k.startswith('_')} for e in events]
    return labels,event_summaries,summary


def region_entries(labels,events,source,source_hash):
    parents={int(e['child']):int(e['parent']) for e in events}
    for number,ident in enumerate(np.unique(labels),1):
        ident=int(ident);ids=np.flatnonzero(labels==ident)
        role='主体' if ident==0 else ('主分支' if parents.get(ident)==0 else '子分支')
        name=f'{number:02d}_{role}'+('' if ident==0 else f'_{ident:02d}')
        # 'file' is an internal display key kept for the existing native viewer;
        # its value is a logical region name, never an on-disk PCD filename.
        entry={'number':number,'label':ident,'name':role,'region_name':name,'file':name,
            'parent_label':parents.get(ident),'point_count':len(ids),
            'source_pcd':str(source),'source_sha256':source_hash}
        yield entry,ids


def record_failure(output,source,source_hash,error,extra=None):
    record={'complete':False,'status':'failed','input_model':str(source),'input_sha256':source_hash,
        'created_at':datetime.now().isoformat(timespec='seconds'),
        'error_type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc(),
        'note':'本次计算未完成，已保存的部件仅供排查，不存在有效的本次总体积。'}
    if extra:record.update(extra)
    if record.get('status')=='refused':
        record['note']='本次计算被拒绝：表面闭合性检查未通过，未生成有效体积。'
    try:
        (output/'计算报告.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=[record['note'],'输入：'+str(source)]
        if extra:lines.append('覆盖率指标：'+json.dumps(extra,ensure_ascii=False))
        lines.append(record['traceback'])
        (output/'运行失败.txt').write_text('\n'.join(lines),encoding='utf-8')
        for name in ['体积汇总.txt','部件体积.csv']:
            target=output/name
            if target.is_file():target.unlink()
    except OSError as log_error:
        print('失败记录未能完整保存：',log_error,flush=True)


def run_without_lock(input_path=None,output_folder=None,open_viewer=None):
    """Read one original PCD, clear Volume, segment in memory, integrate, then view."""
    validate_parameters();validate_segmentation_parameters()
    source=Path(INPUT_PCD if input_path is None else input_path).resolve()
    if source.suffix.lower()!='.pcd':raise ValueError('输入必须是原始PCD点云。')
    source_hash=digest(source);points=read_points(source)
    if len(points)<100 or not np.isfinite(points).all():raise ValueError('原始点云不足100点或坐标无效。')
    if np.max(np.ptp(points,axis=0))<=1e-12:raise ValueError('原始点云全部重合。')
    if digest(source)!=source_hash:raise RuntimeError('读取期间输入发生变化，尚未清理旧结果。')
    output=prepare_volume_output(source,output_folder)
    print('已清空Volume内旧结果：',output,flush=True)
    parts=[];started=time.perf_counter()
    try:
        labels,events,segmentation=segment_in_memory(points)
        rows=[];records=[];processed_points=0
        count=len(np.unique(labels))
        for index,(entry,ids) in enumerate(region_entries(labels,events,source,source_hash),1):
            print(f"2/3 [{index}/{count}] 切片并计算 {entry['region_name']}：{len(ids)}点",flush=True)
            region_points=points[ids]
            if len(region_points)<6:raise ValueError('部件点数不足6，不能忽略该部件或记为零体积：'+entry['region_name'])
            result=calculate_part(region_points)
            # All saved slice source indices must now reference the ORIGINAL
            # input cloud, not a removed intermediate regional PCD file.
            result['source_indices']=[ids[local_indices] for local_indices in result['source_indices']]
            save_part(output/entry['region_name'],entry,region_points,result)
            parts.append({'entry':entry,'points':region_points,'result':result})
            processed_points+=len(ids)
            record={'number':entry['number'],'region':entry['region_name'],'label':entry['label'],
                'parent_label':entry['parent_label'],'point_count':len(ids),'slice_count':len(result['layers']),
                'volume_m3':result['volume_m3'],'diagnostic_global_outer_volume_m3':result.get('diagnostic_global_outer_volume_m3'),'area_route_counts':result.get('area_route_counts',{}),'guard_recovered_volume_m3':result.get('guard_recovered_volume_m3'),'warnings':result['warnings']}
            records.append(record)
            rows.append({'number':entry['number'],'region':entry['region_name'],'label':entry['label'],
                'point_count':len(ids),'slice_count':len(result['layers']),
                'volume_m3':f"{result['volume_m3']:.5f}",'warning_types':len(result['warnings']),
                'status':'有提示，请检查' if result['warnings'] else '计算完成'})
        if processed_points!=len(points):raise RuntimeError('部件点数之和与原始点云不一致，停止汇总。')
        if digest(source)!=source_hash:raise RuntimeError('计算期间原始点云发生变化，本次结果无效。')
        total=math.fsum(r['volume_m3'] for r in records)
        warning=any(r['warnings'] for r in records) or any(d['needs_review'] for d in segmentation['diagnostics'])
        report={'algorithm':'in-memory segmentation v4 + PCA1 guarded component slice volume v4 / '+AREA_METHOD,
            'implementation_sources':_IMPLEMENTATION_SOURCES,
            'input_model':str(source),'input_sha256':source_hash,'original_point_count':len(points),
            'partition_point_count_sum':processed_points,'partition_complete':True,
            'created_at':datetime.now().isoformat(timespec='seconds'),'complete':True,
            'status':'complete_with_warnings' if warning else 'complete','accuracy_verified':False,
            'units':{'length':'m','area':'m²','volume':'m³'},'part_count':len(records),'parts':records,
            'total_volume_m3':total,'total_display_m3':f'{total:.5f}',
            'diagnostic_global_outer_total_m3':math.fsum(r['diagnostic_global_outer_volume_m3'] for r in records) if all(r.get('diagnostic_global_outer_volume_m3') is not None for r in records) else None,
            'diagnostic_comparison_note':'仅比较相同取点上的全局外包络，不是参考真值，也不是旧版全部参数重新计算。',
            'volume_computed':True,'segmentation':segmentation,
            'cut_planes_reference_not_used_for_endpoint_correction':[
                {k:v for k,v in e.items() if not k.startswith('_')} for e in events],
            'parameters':{'area_method':AREA_METHOD,'angular_bins':ANGULAR_BINS,
                'expand_sparse_interior':EXPAND_SPARSE_INTERIOR,'minimum_slice_points':MIN_SLICE_POINTS,
                'component_gap_m':COMPONENT_GAP_M,'component_gap_factor':COMPONENT_GAP_FACTOR,
                'fit_neighbor_bins':FIT_NEIGHBOR_BINS,'fit_min_points':FIT_MIN_POINTS,
                'fit_max_relative_residual':FIT_MAX_REL_RESIDUAL,'allow_component_band_expansion':ALLOW_COMPONENT_BAND_EXPANSION,
                'guard_open_components':GUARD_OPEN_COMPONENTS,'max_unresolved_point_fraction':MAX_UNRESOLVED_POINT_FRACTION,
                'thickness_m':THICKNESS,'half_width_m':D_SHORT,'alpha_factor':RADIUS_VALUE,
                'end_layers':END_LAYERS,'minimum_alpha_points':MIN_POINTS_ALPHA,'top_band_width_m':TOP_BAND_WIDTH,
                'surface_closure_gate':ENABLE_SURFACE_CLOSURE_GATE,'surface_closure_voxel':SURFACE_CLOSURE_VOXEL,
                'surface_closure_max_resultant':SURFACE_CLOSURE_MAX_RESULTANT,'surface_closure_knn':SURFACE_CLOSURE_KNN},
            'elapsed_seconds':time.perf_counter()-started,
            'limitations':['分割和PCA保持原规则，截面采用新模式时先分连通轮廓再局部插值；未执行模型测试，不保证精度改善。',
                '闭合支撑分域仍依赖采样；开放或不确定层回退全局包络可能再次包入真实空隙，必须检查area_route及guard_reason；不是已验证的通用拓扑恢复。',
                '分割开口未补点、未按切割平面额外修正端部，连接处仍可能存在偏差。',
                '最长PCA主轴为固定平行切片方向，没有沿弯曲中心线调整。',
                '旧模式才使用端部α，Python与PCL不保证逐点或浮点结果完全一致。',
                '原始坐标按米解释，计算完成不代表精度验证通过。']}
        print('3/3 汇总总体积并保存最终分析资料……',flush=True)
        write_csv(output/'部件体积.csv',rows)
        lines=['输入模型：'+str(source),'单位：m³','']
        lines += [f"{r['number']:02d} {r['region']}：{r['volume_m3']}" for r in rows]
        lines += ['',f'总体积：{total:.5f} m³','使用未舍入部件值求和，显示均保留5位小数。',
            '状态：'+report['status'],'提示：没有保存分割中间文件；此结果仍需检查算法误差。']
        (output/'体积汇总.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        instructions='直接在VSCode运行，顶部修改INPUT_PCD和参数。\n运行前先取得共享锁，直到计算及显示窗口结束才释放；锁占用时退出，不清空Volume。锁位于Volume外的.volume_pipeline.lock，不要手动删除持锁文件。所有副本须更新后使用同一锁机制；旧副本或外部手工清理仍可能破坏结果。输入读取检查通过后先清空固定Volume目录内全部旧结果；不清理Segmentation，不读取部件清单。\n分割在内存中完成，各原始点只归属一个部件；不保存部件PCD、完整分割PCD、标签数组或工作图。\n红线=最长主轴；青框=代表切面；橙点=投影切片点。N/P切换部件，A/C显示或隐藏主轴/切面。\n切片数据.npz中的source_indices为原始INPUT_PCD的0起始全局点序，不是部件局部点序；index_offsets划分每层。\nraw_xy_m/contour_xy_m配合各自offsets定位每层局部XY；positions_m给出局部Z；local_to_world还原投影切片的世界坐标。\n取点带可能重叠，一个原始点可用于多层截面积估计；体积仍按层间距梯形积分，不以重复点数计体积。\n切片资料是最终分析输出，不是分割中间结果。新模式多环数据在loop_xy_m/loop_offsets内，layer_loop_offsets定位每层有哪些环，loop_signs为+1外环/-1假定内环；不能把同层多个环直接连成一个多边形。面积修正贡献排序.csv含area_route（closed_components或global_fallback）、guard_reason及候选分域面积；按相对全局包络的区间体积差排序，不表示真误差。guard_recovered_volume_m3只表示保护机制相对无保护分域的数值变化，不是真实恢复体积。SAVE_ALL_SLICES=False可关闭压缩切片资料。\n默认component_radial_fit启用开放弧保护：仅闭合支撑可靠的轮廓分别计面积；明显开放弧或不确定分域回退整体外包络。闭合分域仍保留局部插值，回退层不对碎片分别积分、不作局部拟合。回退可能偏大，不代表轮廓真实闭合。红线是外环，蓝线是按嵌套假设扣除的内环。原radial_outer/legacy_polar仍可切换。复杂开口、未分离孔洞和非星形截面仍需检查。\n输入、任一部件计算或文件写入失败时，不生成完整总体积；请看运行失败.txt与complete=false报告。\n表面闭合性检查：降采样后按法向合矢量长度R=||mean(n)||判定；R>0.05视为非闭合/单侧表面，直接拒绝出体积（status=refused），不进入分割。阈值按米级、0.003-0.005m采样的14个完整模型与4个单侧遮挡案例标定；换尺度需调整SURFACE_CLOSURE_VOXEL。这是准入检查，不是拓扑证明。\n'
        (output/'使用说明.txt').write_text(instructions,encoding='utf-8')
        # Publish the complete report last so partial results cannot masquerade
        # as a successfully completed current run.
        (output/'计算报告.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    except (Exception,KeyboardInterrupt) as error:
        extra=None
        if isinstance(error,SurfaceClosureError):
            extra={'status':'refused','reason':'surface_closure_check_failed',
                'surface_closure':error.metrics}
        record_failure(output,source,source_hash,error,extra=extra)
        raise
    print(f'总体积：{total:.5f} m³\n结果目录：{output}',flush=True)
    if OPEN_VIEWER if open_viewer is None else open_viewer:show_results(parts)
    return output


def component_section_area(xy,dz,half_width,sampling):
    area,loops,signs,info,flags=component_section_area_unchecked(xy,dz,half_width,sampling)
    info=dict(info);flags=list(flags)
    candidate_metadata=info.get('loop_metadata',[])
    reasons=[]
    if not loops:reasons.append('no_resolved_loops')
    if any(not m.get('closed_support',False) for m in candidate_metadata):reasons.append('open_component_support')
    if len(candidate_metadata)!=len(loops):reasons.append('missing_loop_support')
    if info.get('unresolved_points',0)>max(3,MAX_UNRESOLVED_POINT_FRACTION*len(xy)):
        reasons.append('too_many_unresolved_points')
    if 'ambiguous_overlapping_component_envelopes' in flags:reasons.append('overlapping_envelopes')
    if 'ambiguous_nested_open_component' in flags:reasons.append('ambiguous_nested_open_component')
    if 'invalid_negative_nested_area' in flags:reasons.append('invalid_nested_area')
    info.update({'candidate_component_area_m2':float(area),
        'candidate_component_area_before_fit_m2':info.get('component_area_before_fit_m2',0.),
        'candidate_fitted_vertices':info.get('fitted_vertices',0),
        'candidate_fallback_vertices':info.get('fallback_vertices',0),
        'candidate_loop_metadata':candidate_metadata,
        'guard_reason':';'.join(reasons),'global_recovery_area_delta_m2':0.})
    if GUARD_OPEN_COMPONENTS and reasons:
        # An open arc is not an independent closed cross-section. Recover a
        # single whole-section envelope, instead of summing arc sliver areas.
        # This is an explicit conservative fallback, not a proven topology fix.
        contour=radial_outer_contour(xy,ANGULAR_BINS)
        recovered=ordered_polygon_area(contour)
        used=bool(len(contour)>=3 and recovered>1e-20)
        info.update({'area_route':'global_fallback','resolved_loops':int(used),'negative_loops':0,
            'global_recovery_area_delta_m2':float(recovered-area),
            'component_area_before_fit_m2':float(recovered),'area_fit_delta_m2':0.,
            'fitted_vertices':0,'fallback_vertices':len(contour) if used else 0,
            'loop_metadata':[{'raw_points':len(xy),'area_before_nesting_m2':float(recovered),
                'fitted_vertices':0,'fallback_vertices':len(contour),'closed_support':False,
                'global_fallback':True,'sign':1,'nesting_depth':0}] if used else []})
        flags.append('open_or_uncertain_components_global_fallback')
        if not used:flags.append('global_fallback_has_no_resolved_area')
        return float(recovered),[contour] if used else [],[1] if used else [],info,list(dict.fromkeys(flags))
    info['area_route']='closed_components' if GUARD_OPEN_COMPONENTS else 'unchecked_components'
    return area,loops,signs,info,list(dict.fromkeys(flags))


@contextmanager
def volume_run_lock(input_path):
    """A shared, OS-held lock outside Volume, retained until run/viewer returns.

    Keep the file after unlocking: deleting it would introduce an inode race.
    All updated copies use the same lock, independent of their code locations.
    """
    global _VOLUME_LOCK_HELD
    if not _IN_PROCESS_VOLUME_LOCK.acquire(blocking=False):
        raise RuntimeError('本进程已有一体版任务运行，未清空Volume。')
    stream=None;locked=False
    try:
        import os
        lock_path=Path(_VOLUME_DIRECTORY).absolute().parent/'.volume_pipeline.lock'
        lock_path.parent.mkdir(parents=True,exist_ok=True)
        if lock_path.is_symlink() or (hasattr(lock_path,'is_junction') and lock_path.is_junction()):
            raise ValueError('运行锁不能是链接。')
        descriptor=os.open(str(lock_path),os.O_RDWR|os.O_CREAT,0o600)
        stream=os.fdopen(descriptor,'r+b')
        stream.seek(0,2)
        if stream.tell()==0:stream.write(b'\0');stream.flush()
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('无法取得Volume运行锁：可能已有其他实例占用或锁权限不足。本次未清空Volume；请关闭其他任务及其显示窗口后重试。') from error
        locked=True;_VOLUME_LOCK_HELD=True
        owner={'pid':os.getpid(),'input':str(INPUT_PCD if input_path is None else input_path),
            'started_at':datetime.now().isoformat(timespec='seconds')}
        stream.seek(1);stream.write(json.dumps(owner,ensure_ascii=False).encode('utf-8'));stream.truncate();stream.flush()
        yield
    finally:
        _VOLUME_LOCK_HELD=False
        try:
            if stream is not None:
                try:
                    if locked:
                        stream.seek(0)
                        if os.name=='nt':
                            import msvcrt
                            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
                        else:
                            import fcntl
                            fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
                finally:stream.close()
        finally:_IN_PROCESS_VOLUME_LOCK.release()


def run(input_path=None,output_folder=None,open_viewer=None):
    """Always acquire the shared lock before any run can clear Volume."""
    with volume_run_lock(input_path):
        return run_without_lock(input_path=input_path,output_folder=output_folder,open_viewer=open_viewer)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='单个原始PCD：内存分割、最长主轴切片和体积汇总')
    parser.add_argument('--input',dest='input_path',help='原始PCD路径；也可直接修改顶部INPUT_PCD')
    parser.add_argument('--no-view',action='store_true',help='关闭窗口供外部批处理调用')
    args=parser.parse_args();run(args.input_path,open_viewer=False if args.no_view else None)
