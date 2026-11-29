from pathlib import Path
from datetime import datetime
import json,hashlib,shutil

dataset=Path(r'E:\论文实验\07_多分支参数敏感性\20261106_160710')
folder=Path(r'E:\论文实验\插图');stem='Fig5_多分支参数敏感性'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
csvhash=sha(folder/'Fig5_参数敏感性源数据.csv')
backup=folder/('备份_Fig5样式_'+datetime.now().strftime('%Y%m%d_%H%M%S'));backup.mkdir()
for name in [stem+'.png',stem+'.pdf','Fig5_绘图记录.json']:
 shutil.copy2(folder/name,backup/name)
src=Path(__file__).with_name('plot_branch_sensitivity.py')
shutil.copy2(src,backup/src.name)
code=src.read_text(encoding='utf-8')
code=code.replace("root=Path(Path('branch_sensitivity_active.txt').read_text(encoding='utf-8').strip())",f'root=Path({str(dataset)!r})')
code=code.replace("assert not (out/(stem+'.png')).exists()",'# Restyling of the existing figure is authorized; previous files are backed up.')
code=code.replace("'font.size':8.5,'axes.titlesize':8.5,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5", "'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8")
code=code.replace('linewidth=1.15','linewidth=1.25,markeredgewidth=.9')
code=code.replace("ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',which='major'", "ax.tick_params(direction='out',width=.6,length=3);ax.tick_params(which='minor',width=.45,length=1.5);ax.spines[['top','right']].set_visible(False);ax.grid(which='major'")
code=code.replace("markersize=4) for _,st,c,mk,lb", "markersize=4,linewidth=1.25,markeredgewidth=.9) for _,st,c,mk,lb")
code=code.replace('bbox_to_anchor=(.53,1.0)','bbox_to_anchor=(.52,.995)')
exec(compile(code,str(src),'exec'),{'__file__':str(Path(__file__).resolve()),'__name__':'__main__'})
assert sha(folder/'Fig5_参数敏感性源数据.csv')==csvhash
metadata=json.loads((folder/'Fig5_绘图记录.json').read_text(encoding='utf-8'))
metadata.update({'style_reference':'Figures 1, 2 and 4','font_family':'Times New Roman','font_size_pt':9,'tick_font_size_pt':8,'legend_font_size_pt':8,'curve_width_pt':1.25,'marker_size_pt':4,'major_grid':'light gray 0.45 pt','old_figure_backup':str(backup),'data_csv_sha256_unchanged':csvhash})
(folder/'Fig5_绘图记录.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
print('Data unchanged; backup:',backup)
