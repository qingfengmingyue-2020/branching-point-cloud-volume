from pathlib import Path
import json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(Path('branch_compare_active.txt').read_text(encoding='utf-8').strip())
data=json.loads((root/'results/analysis.json').read_text(encoding='utf-8'))
out=Path(r'E:\论文实验\插图');stem='Fig4_规则多分支_分解消融'
assert not (out/(stem+'.png')).exists()
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.65})
fig,axes=plt.subplots(1,2,figsize=(16/2.54,8.5/2.54),sharey=True)
for j,state in enumerate(['Closed','Open']):
 ax=axes[j];g=[r for r in data['ablation'] if r['state']==state];assert len(g)==4
 a=np.array([r['full_ARE_pct'] for r in g]);b=np.array([r['no_decomposition_ARE_pct'] for r in g])
 assert np.all(a>0) and np.all(b>0)
 for i,(aa,bb) in enumerate(zip(a,b)):ax.plot([i,i],[aa,bb],color='#AAB1B8',linewidth=1.6,zorder=1)
 ax.scatter(range(4),a,s=33,color='#1765A8',marker='o',zorder=3)
 ax.scatter(range(4),b,s=31,color='#E28A19',marker='s',zorder=3)
 ax.set_yscale('log');ax.set_ylim(.005,50);ax.set_xlim(-.45,3.45)
 ax.set_xticks(range(4),['Y-shaped','Cross','Tree','Root']);ax.set_xlabel('Geometry')
 ax.set_title(('(a) Closed' if j==0 else '(b) Terminal-open'),pad=8)
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',which='major',color='#DDDDDD',linewidth=.45);ax.set_axisbelow(True)
axes[0].set_ylabel('Absolute relative error (%)')
fig.legend(handles=[Line2D([0],[0],color='#1765A8',marker='o',linestyle='none',label='Full pipeline (proposed)'),Line2D([0],[0],color='#E28A19',marker='s',linestyle='none',label='Without decomposition')],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.52,1.0),fontsize=8)
fig.subplots_adjust(left=.11,right=.985,bottom=.18,top=.81,wspace=.16)
fig.savefig(out/(stem+'.png'),dpi=600,facecolor='white');fig.savefig(out/(stem+'.pdf'));plt.close(fig)
shutil.copy2(root/'results/ablation.csv',out/'Fig4_分解消融源数据.csv')
shutil.copy2(root/'results/run_results.csv',out/'TableVI_多分支六配置对比源数据.csv')
(out/'Fig4_绘图记录.json').write_text(json.dumps({'experiment':str(root),'figure_width_cm':16,'figure_height_cm':8.5,'png_dpi':600,'log_axis':True,'repeated_runs':False,'lines':'Connect two estimates for the same case, not uncertainty bars.','ablation':'Joint removal of component partitioning and per-component PCA; identical area estimator and integration parameters.'},ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(__file__,root/'code'/Path(__file__).name)
print(out/(stem+'.png'))
