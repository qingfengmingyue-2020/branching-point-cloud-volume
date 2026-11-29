from pathlib import Path
import json,math,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter,FixedLocator,LogLocator

root=Path(Path('branch_sensitivity_active.txt').read_text(encoding='utf-8').strip())
data=json.loads((root/'results/analysis.json').read_text(encoding='utf-8'));rows=data['rows']
manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
out=Path(r'E:\论文实验\插图');stem='Fig5_多分支参数敏感性'
assert not (out/(stem+'.png')).exists()
plt.rcParams.update({'font.family':'Times New Roman','font.size':8.5,'axes.titlesize':8.5,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.65})
positive=[r['ARE_pct'] for r in rows if r['status']!='failed' and r['ARE_pct']>0]
lo=10**math.floor(math.log10(min(positive)));hi=10**math.ceil(math.log10(max(positive)))
if max(positive)>.85*hi:hi*=1.5
fig,axes=plt.subplots(1,3,figsize=(16/2.54,7.5/2.54),sharey=True)
series=[('03_','Closed','#35AD7A','o','Tree, closed'),('03_','Open','#35AD7A','s','Tree, terminal-open'),('04_','Closed','#8D70CF','o','Root, closed'),('04_','Open','#8D70CF','s','Root, terminal-open')]
for j,(group,title,xlabel) in enumerate([('step','(a) Slice spacing','Slice spacing (m)'),('band','(b) Projection half-width','Projection half-width (m)'),('core','(c) Core thickness factor','Core thickness factor')]):
 ax=axes[j]
 for family,state,color,marker,label in series:
  g=sorted([r for r in rows if r['family'].startswith(family) and r['state']==state and r['group']==group],key=lambda r:r['value'])
  x=np.array([r['value'] for r in g]);y=np.array([r.get('ARE_pct',np.nan) if r['status']!='failed' else np.nan for r in g])
  ax.plot(x,np.where(y>0,y,np.nan),color=color,marker=marker,markersize=4,linewidth=1.15,linestyle='-' if state=='Closed' else '--',markerfacecolor=color if state=='Closed' else 'white')
  for xx,yy in zip(x,y):
   if yy==0:ax.annotate('0',(xx,0),xycoords=('data','axes fraction'),xytext=(0,3),textcoords='offset points',ha='center',fontsize=6,color=color)
  failed=[r for r in g if r['status']=='failed']
  if failed:ax.text(.02,.95,label+' failed: '+','.join(str(r['value']) for r in failed),transform=ax.transAxes,fontsize=5,va='top',color=color)
 ax.axvline(manifest['default_values'][group],linestyle=':',color='#888888',linewidth=.9,zorder=0)
 ax.set_title(title,pad=8);ax.set_xlabel(xlabel);ax.set_yscale('log');ax.set_ylim(lo,hi)
 vals=manifest['groups'][group];ax.xaxis.set_major_locator(FixedLocator(vals));ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f' if group=='band' else '%.2f'))
 span=max(vals)-min(vals);ax.set_xlim(min(vals)-span*.09,max(vals)+span*.09)
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',which='major',color='#DDDDDD',linewidth=.45);ax.set_axisbelow(True)
axes[0].set_ylabel('Absolute relative error (%)')
handles=[Line2D([0],[0],color=c,marker=mk,linestyle='-' if st=='Closed' else '--',markerfacecolor=c if st=='Closed' else 'white',label=lb,markersize=4) for _,st,c,mk,lb in series]
fig.legend(handles=handles,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.53,1.0),fontsize=8)
fig.subplots_adjust(left=.09,right=.99,bottom=.20,top=.74,wspace=.16)
fig.savefig(out/(stem+'.png'),dpi=600,facecolor='white');fig.savefig(out/(stem+'.pdf'));plt.close(fig)
shutil.copy2(root/'plot_data/parameter_curves.csv',out/'Fig5_参数敏感性源数据.csv')
(out/'Fig5_绘图记录.json').write_text(json.dumps({'experiment':str(root),'width_cm':16,'height_cm':7.5,'png_dpi':600,'log_error_axis_limits':[lo,hi],'default_lines':manifest['default_values'],'trials':56,'only_one_factor_changed':True,'no_smoothing_or_error_bars':True,'zero_handling':'Explicit zero annotations at axis baseline, no artificial constants.','timing':'Stage-specific preparation differs; see report.','default_settings_not_retuned':True},ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(__file__,root/'code'/Path(__file__).name)
print(out/(stem+'.png'))
