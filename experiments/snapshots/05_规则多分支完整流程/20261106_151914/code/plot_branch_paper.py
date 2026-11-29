from pathlib import Path
import json,hashlib,shutil,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from run_branch_full_experiment import read_raw,csvwrite

root=Path(Path('branch_full_active.txt').read_text(encoding='utf-8').strip())
m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
results=json.loads((root/'results.json').read_text(encoding='utf-8'))
out=Path(r'E:\论文实验\插图');stem='Fig3_规则多分支分割效果'
assert not (out/(stem+'.png')).exists() or '--layout-update' in sys.argv
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(16/2.54,14/2.54),facecolor='white')
grid=fig.add_gridspec(3,4,height_ratios=[1,1,.83],left=.005,right=.995,bottom=.025,top=.965,wspace=.01,hspace=.12)
names=['Y-shaped','Cross','Tree','Root'];cache={};rois={2:(np.array([0,0,1.4]),.43),3:(np.array([0,0,1.9]),.40)}
def draw(ax,points,labels,mapping,radius,center):
 for row in mapping:
  ids=np.flatnonzero(labels==row['label'])
  if not len(ids):continue
  ids=ids[np.linspace(0,len(ids)-1,min(6500,len(ids)),dtype=int)]
  q=points[ids];ax.scatter(*q.T,s=.45,c=row['color_hex'],depthshade=False,rasterized=True)
 for setlim,c in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center):setlim(c-radius,c+radius)
 ax.set_box_aspect([1,1,1]);ax.view_init(12,-65);ax.set_axis_off()
def cube(center,radius):
 signs=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])
 vertices=center+signs*radius
 edges=[(i,j) for i in range(8) for j in range(i+1,8) if np.count_nonzero(signs[i]!=signs[j])==1]
 return [[vertices[i],vertices[j]] for i,j in edges]
for i,(e,r) in enumerate(zip(m['inputs'],results)):
 folder=Path(e['output']);raw=read_raw(folder/'彩色分割总览.pcd');points=np.column_stack([raw[k] for k in 'xyz'])
 labels=np.load(folder/'分割标签与原始点索引.npz')['labels'];mapping=json.loads((folder/'标签颜色对应表.json').read_text(encoding='utf-8'))
 assert len(points)==e['point_count'] and len(mapping)==r['parts']
 ax=fig.add_subplot(grid[i//4,i%4],projection='3d')
 bounds=np.asarray(e['bounds_m']);center=bounds.mean(0)
 draw(ax,points,labels,mapping,1.73,center)
 ax.set_title(f"({chr(97+i)}) {names[i%4]}\n{'Closed' if i<4 else 'Terminal-open'}; {r['parts']} parts",fontsize=8,pad=-1)
 if i%4 in rois:
  c,rad=rois[i%4];c=c+np.asarray(e['translation_m'])
  ax.add_collection3d(Line3DCollection(cube(c,rad),colors='#555555',linewidths=.4,linestyles='dashed'))
  sel=np.all(np.abs(points-c)<=rad,axis=1);cache[i]=(points[sel],labels[sel],mapping,c,rad)
for j,i in enumerate([2,6,3,7]):
 points,labels,mapping,center,radius=cache[i]
 ax=fig.add_subplot(grid[2,j],projection='3d');draw(ax,points,labels,mapping,radius,center)
 ax.set_title(f"({chr(105+j)}) {names[i%4]} junction\n{'Closed' if i<4 else 'Terminal-open'}",fontsize=8,pad=-4)
fig.savefig(out/(stem+'.png'),dpi=600,facecolor='white')
fig.savefig(out/(stem+'.pdf'));plt.close(fig)
rows=[]
for i in range(4):
 for k in [i,i+4]:
  e=m['inputs'][k];r=results[k]
  rows.append({'model':names[i],'input':'Closed' if k<4 else 'Open','point_count':e['point_count'],'parts':r['parts'],'volume_m3':r['volume_m3'],'reference_volume_m3':r['reference_volume_m3'],'ARE_pct':r['absolute_relative_error_pct'],'core_seconds':r['core_seconds'],'input_sha256':e['pcd_sha256'],'result_directory':e['output']})
csvwrite(out/'TableV_规则多分支八案例.csv',rows)
record={'experiment':str(root),'figure':stem,'width_cm':16,'height_cm':14,'png_dpi':600,'overview_half_range_m':1.73,'view_elevation_azimuth_degrees':[12,-65],
'zoom_regions':{'tree_center_m':[0,0,1.4],'tree_half_width_m':.43,'root_center_m':[0,0,1.9],'root_half_width_m':.40},
'display_points_only_subsampled':True,'segmentation_labels_unmodified':True,'colors':'original saved region colors; no anatomical label matching across input states','pdf':'embedded vector text with rasterized point rendering'}
(out/'Fig3_绘图记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(__file__,root/'code'/Path(__file__).name)
print(out/(stem+'.png'))
