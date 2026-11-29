from pathlib import Path
from datetime import datetime
import csv,json,hashlib,shutil,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FormatStrFormatter,LogLocator

SRC=Path(Path('density5_active.txt').read_text(encoding='utf-8').strip())
OUT=Path(r'E:\论文实验\插图')
STEMS=['01_闭合点云_误差与采样间距','02_开口点云_误差与采样间距','03_本方法_闭合开口误差对照','04_计算时间与实际点数']
source=SRC/'plot_data/error_spacing_and_time_points.csv'
with source.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==200
for r in rows:
 for k in ['voxel_m','absolute_relative_error_pct','core_seconds']:r[k]=float(r[k]) if r[k] else float('nan')
 r['points']=int(r['points']) if r['points'] else 0
MODELS=['圆柱','圆锥','弯管','单叶双曲面体']
TITLES=['Cylinder','Cone','Curved tube','Truncated one-sheet hyperboloid']
METHODS=['Proposed_section','PCA_2D_convex','Voxel_fill','Poisson_PCL','Convex_3D']
LABELS=['Proposed','PCA + 2D convex hull','Voxel filling','Poisson (PCL)','3D convex hull']
COLORS=['#1765A8','#E28A19','#32966A','#9257A8','#C44E52']
MARKERS=['o','s','^','D','v']
W=np.array([.001,.003,.005,.007,.009])
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,'pdf.fonttype':42,'ps.fonttype':42,
 'axes.linewidth':.65,'lines.linewidth':1.2,'lines.markersize':4,'savefig.facecolor':'white','axes.unicode_minus':False})
def select(model,method,state,sort='voxel_m'):
 rs=sorted([r for r in rows if r['model']==model and r['method']==method and r['state']==state],key=lambda r:r[sort]);assert len(rs)==5
 return rs
def setup(ax,i):
 ax.set_title(f'({chr(97+i)}) {TITLES[i]}',pad=7)
 ax.spines[['top','right']].set_visible(False);ax.tick_params(direction='out',width=.6,length=3)
 ax.grid(True,which='major',color='#DDDDDD',linewidth=.45);ax.set_axisbelow(True)
def spacing(ax):
 ax.set_xlim(.00065,.00935);ax.xaxis.set_major_locator(FixedLocator(W));ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
 ax.set_xlabel('Nominal voxel width (m)')
def save(fig,folder,stem):
 fig.savefig(folder/(stem+'.png'),dpi=600);fig.savefig(folder/(stem+'.pdf'));plt.close(fig)
def method_handles():return [Line2D([0],[0],color=c,marker=m,label=l,linestyle=':' if l=='Poisson (PCL)' else '-') for c,m,l in zip(COLORS,MARKERS,LABELS)]
warn_handle=Line2D([0],[0],color='#333333',marker='x',linestyle='none',label='Poisson: edge warning')
stage=SRC/('figures_'+datetime.now().strftime('%Y%m%d_%H%M%S'));stage.mkdir(parents=True)
limits={}
all_positive=[r['absolute_relative_error_pct'] for r in rows if r['absolute_relative_error_pct']>0]
common_lower=10**math.floor(math.log10(min(all_positive)));common_upper=10**math.ceil(math.log10(max(all_positive)))
if max(all_positive)>.85*common_upper:common_upper*=1.5
for state,stem in zip(['closed','open'],STEMS[:2]):
 lower,upper=common_lower,common_upper
 limits[state]=[lower,upper]
 fig,axes=plt.subplots(2,2,figsize=(16/2.54,13/2.54))
 for i,ax in enumerate(axes.flat):
  setup(ax,i);spacing(ax);ax.set_yscale('log');ax.set_ylim(lower,upper)
  for method,label,color,marker in zip(METHODS,LABELS,COLORS,MARKERS):
   rs=select(MODELS[i],method,state);x=np.array([r['voxel_m'] for r in rs]);y=np.array([r['absolute_relative_error_pct'] for r in rs])
   ax.plot(x,np.where(y>0,y,np.nan),color=color,linestyle=':' if method=='Poisson_PCL' else '-',zorder=3 if method=='Proposed_section' else 2)
   good=np.array([r['status']=='ok' for r in rs])&(y>0)
   ax.scatter(x[good],y[good],marker=marker,s=17,color=color,zorder=4)
   bad=np.array([r['status']=='diagnostic_warning' for r in rs])&(y>0)
   if bad.any():ax.scatter(x[bad],y[bad],marker='x',s=30,color=color,linewidths=1.2,zorder=5)
   for xx,yy in zip(x,y):
    if yy==0:ax.annotate('0',(xx,0),xycoords=('data','axes fraction'),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7,color=color)
   failed=[f"{r['voxel_m']:.3f}" for r in rs if r['status']=='failed']
   if failed:ax.text(.01,.98,label+' failed: '+', '.join(failed),transform=ax.transAxes,va='top',fontsize=6,color=color)
  ax.yaxis.set_major_locator(LogLocator(base=10,numticks=7));ax.set_ylabel('Absolute relative error (%)')
 fig.legend(handles=method_handles()+[warn_handle],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.52,1.0),columnspacing=1.4)
 fig.subplots_adjust(left=.105,right=.985,bottom=.105,top=.85,hspace=.52,wspace=.32)
 save(fig,stage,stem)
fig,axes=plt.subplots(2,2,figsize=(16/2.54,12.5/2.54))
for i,ax in enumerate(axes.flat):
 setup(ax,i);spacing(ax)
 for state,color,marker,style in [('closed',COLORS[0],'o','-'),('open','#D45B48','s','--')]:
  rs=select(MODELS[i],'Proposed_section',state)
  ax.plot(W,[r['absolute_relative_error_pct'] for r in rs],color=color,marker=marker,linestyle=style,label='Closed' if state=='closed' else 'Terminal-open')
 ax.set_ylim(bottom=0);ax.set_ylabel('Absolute relative error (%)')
handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.52,.997))
fig.subplots_adjust(left=.105,right=.985,bottom=.11,top=.89,hspace=.52,wspace=.32);save(fig,stage,STEMS[2])
fig,axes=plt.subplots(2,2,figsize=(16/2.54,13.8/2.54))
for i,ax in enumerate(axes.flat):
 setup(ax,i)
 for method,color,marker in zip(METHODS,COLORS,MARKERS):
  for state,style in [('closed','-'),('open','--')]:
   rs=select(MODELS[i],method,state,sort='points');x=np.array([r['points'] for r in rs]);y=np.array([r['core_seconds'] for r in rs])
   ax.plot(x,y,color=color,linestyle=style)
   ok=np.array([r['status']=='ok' for r in rs]);bad=np.array([r['status']=='diagnostic_warning' for r in rs])
   ax.scatter(x[ok],y[ok],marker=marker,s=17,edgecolors=color,facecolors=color if state=='closed' else 'white',zorder=4)
   if bad.any():ax.scatter(x[bad],y[bad],marker='x',s=30,color=color,linewidths=1.2,zorder=5)
 ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Number of points');ax.set_ylabel('Computation time (s)')
legend=[Line2D([0],[0],color=c,marker=m,label=l) for c,m,l in zip(COLORS,MARKERS,LABELS)]
legend += [Line2D([0],[0],color='#555555',linestyle=s,label=l) for s,l in [('-','Closed'),('--','Terminal-open')]]+[warn_handle]
fig.legend(handles=legend,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.52,1.0),columnspacing=1.4)
fig.subplots_adjust(left=.105,right=.985,bottom=.10,top=.81,hspace=.52,wspace=.32);save(fig,stage,STEMS[3])
shutil.copy2(source,stage/'绘图源数据.csv')
script=Path(__file__).read_text(encoding='utf-8').replace("SRC=Path(Path('density5_active.txt').read_text(encoding='utf-8').strip())",f'SRC=Path({str(SRC)!r})')
(stage/'plot_density_figures.py').write_text(script,encoding='utf-8')
info={'experiment':str(SRC),'source_csv':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'n_records':200,
 'original_records_reused':120,'new_runs':80,'figure_width_cm':16,'png_dpi':600,'pdf_fonttype':42,'error_axis_limits':limits,
 'zero_error_points':sum(r['absolute_relative_error_pct']==0 for r in rows),'poisson_edge_warning_records':sum(r['status']=='diagnostic_warning' for r in rows),
 'plotting':'No smoothing, interpolation fits, artificial constants, or repeated-seed error bars; warning volumes retained for diagnosis.'}
(stage/'绘图记录.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
(stage/'图片说明.txt').write_text('五方法版，共200组：原120组不重算，新增泊松与三维凸包80组。\n01/02：闭合/开口误差，纵轴对数；两张图使用相同上下限，由全部正误差自动确定，避免裁掉凸包的小误差。泊松点×代表边质量警告，其体积仅用于诊断，不是合格闭合重建精度证据；退化面计数另见实验报告。\n03：仅本方法闭合/开口对照，线性纵轴，各子图独立范围。\n04：五方法时间/实际点数，双对数轴；实线闭合、虚线开口。仅单次运行且新增方法来自补算轮次，不作统计速度结论；开口切片不含预载闭合PCA成本。\n每点仅一次运行，无随机采样置信区间。未添加小常数，若误差恰为0，仅在轴底文字标0，不伪造正数。PNG为600dpi，PDF为矢量嵌入字体。替换前的三方法图保存在备份目录。本次不修改论文。\n',encoding='utf-8')
(stage/'英文图注.txt').write_text('01. Sampling-density response on closed synthetic surface point clouds: (a) cylinder, (b) cone, (c) curved tube, and (d) truncated one-sheet hyperboloid. The ordinate is absolute relative error on a logarithmic scale. Cross markers denote Poisson outputs with recorded edge-quality warnings; their returned volumes are shown for diagnosis. Lines connect the tested samples without fitting.\n\n02. Sampling-density response after terminal-cap removal, using the same model order and error-axis limits as in 01. Both caps are absent for the cylinder, curved tube, and hyperboloid; only the basal cap is absent for the cone. References remain the complete closed-solid volumes. Poisson cross markers have the same diagnostic meaning as in 01.\n\n03. Closed versus terminal-open errors of the proposed sectional estimator. Linear error axes are scaled independently for each model. Each open case reuses its corresponding closed-case PCA frame and slicing positions.\n\n04. Computation time versus actual point count for five implementations. Colors and markers distinguish methods; solid and dashed lines indicate closed and terminal-open inputs. Both axes are logarithmic. Times are single executions from separate experiment rounds; open sectional timings exclude preloading the reused closed PCA frame. These are descriptive measurements without statistical uncertainty estimates.\n',encoding='utf-8')
Path('density5_plot_stage.txt').write_text(str(stage),encoding='utf-8')
print(stage)
