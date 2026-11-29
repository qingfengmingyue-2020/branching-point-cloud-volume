from pathlib import Path
from datetime import datetime
import hashlib,json,shutil

folder=Path(r'E:\论文实验\插图')
backup=folder/('备份_图4图5次刻度_'+datetime.now().strftime('%Y%m%d_%H%M%S'));backup.mkdir()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
items=[('plot_branch_ablation.py','Fig4_规则多分支_分解消融','Fig4_绘图记录.json','Fig4_分解消融源数据.csv'),('plot_branch_sensitivity.py','Fig5_多分支参数敏感性','Fig5_绘图记录.json','Fig5_参数敏感性源数据.csv')]
for script,stem,meta,csv in items:
 original_hash=sha(folder/csv)
 for filename in [stem+'.png',stem+'.pdf',meta]:shutil.copy2(folder/filename,backup/filename)
 source=Path(__file__).with_name(script);code=source.read_text(encoding='utf-8');shutil.copy2(source,backup/script)
 code=code.replace("assert not (out/(stem+'.png')).exists()",'# Authorized update; originals backed up.')
 if 'sensitivity' in script:
  code=code.replace("'font.size':8.5,'axes.titlesize':8.5,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5", "'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8")
  code=code.replace('linewidth=1.15','linewidth=1.25,markeredgewidth=.9')
  code=code.replace("ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',which='major'", "ax.tick_params(direction='out',width=.6,length=3);ax.spines[['top','right']].set_visible(False);ax.grid(which='major'")
  code=code.replace("markersize=4) for _,st,c,mk,lb", "markersize=4,linewidth=1.25,markeredgewidth=.9) for _,st,c,mk,lb")
  code=code.replace('bbox_to_anchor=(.53,1.0)','bbox_to_anchor=(.52,.995)')
 inject="from matplotlib.ticker import NullLocator\nfor column,axis in enumerate(axes.flat):\n axis.yaxis.set_minor_locator(NullLocator())\n axis.tick_params(axis='y',which='minor',left=False,right=False)\n axis.tick_params(axis='y',which='major',labelleft=(column==0),labelright=False)\n assert axis.get_xlabel() and len(axis.yaxis.get_minorticklocs())==0\n"
 code=code.replace('fig.savefig(out/(stem+',inject+'fig.savefig(out/(stem+',1)
 exec(compile(code,str(source),'exec'),{'__file__':str(Path(__file__).resolve()),'__name__':'__main__'})
 assert sha(folder/csv)==original_hash
 record=json.loads((folder/meta).read_text(encoding='utf-8'));record.update({'minor_y_ticks':False,'major_y_labels_leftmost_only':True,'all_x_labels_retained':True,'data_csv_sha256_unchanged':original_hash,'previous_figures_backup':str(backup)})
 if 'sensitivity' in script:record.update({'font_family':'Times New Roman','font_size_pt':9,'tick_font_size_pt':8,'curve_width_pt':1.25,'marker_size_pt':4})
 (folder/meta).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('Both figures simplified; data unchanged. Backup:',backup)
