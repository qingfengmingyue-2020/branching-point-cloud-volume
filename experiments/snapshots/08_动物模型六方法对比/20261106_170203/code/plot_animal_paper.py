from pathlib import Path
import json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_branch_full_experiment import read_raw
root=Path(Path('animal_active.txt').read_text(encoding='utf-8').strip())
m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
rows=json.loads((root/'results/all_results.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42})
fig=plt.figure(figsize=(16/2.54,12/2.54))
for i,e in enumerate(m['inputs']):
 out=Path(e['output']);raw=read_raw(out/'彩色分割总览.pcd');labels=np.load(out/'分割标签与原始点索引.npz')['labels']
 mapping=json.loads((out/'标签颜色对应表.json').read_text(encoding='utf-8'))
 ax=fig.add_subplot(2,3,i+1,projection='3d')
 for entry in mapping:
  ids=np.flatnonzero(labels==entry['label']);ids=ids[np.linspace(0,len(ids)-1,min(10000,len(ids)),dtype=int)]
  ax.scatter(*[raw[k][ids] for k in 'xyz'],c=entry['color_hex'],s=.28,depthshade=False,rasterized=True)
 bounds=np.asarray(e['bounds_m']);center=bounds.mean(0);rad=max(bounds[1]-bounds[0])*.49
 for fn,c in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center):fn(c-rad,c+rad)
 ax.set_box_aspect([1,1,1]);ax.view_init(14,-65);ax.set_axis_off()
 ax.set_title(f"({chr(97+i)}) {e['english']}; {len(mapping)} parts",fontsize=9,pad=-8)
fig.subplots_adjust(left=0,right=1,top=.96,bottom=0,wspace=0,hspace=.02)
out=Path(r'E:\论文实验\插图');stem='Fig6_动物模型分割效果'
fig.savefig(out/(stem+'.png'),dpi=600,facecolor='white');fig.savefig(out/(stem+'.pdf'));plt.close(fig)
(out/'Fig6_绘图记录.json').write_text(json.dumps({'experiment':str(root),'display_subsampling_only':True,'labels_and_colors':'unaltered saved labels and RGB','independently_fitted_equal_aspect_views':True,'width_cm':16,'height_cm':12,'dpi':600},indent=2),encoding='utf-8')
shutil.copy2(__file__,root/'code'/Path(__file__).name)
print(out/(stem+'.png'))
