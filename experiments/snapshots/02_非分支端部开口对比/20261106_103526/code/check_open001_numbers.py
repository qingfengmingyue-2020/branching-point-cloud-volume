from pathlib import Path
from decimal import Decimal,localcontext
import json,csv
root=Path(Path('open001_active.txt').read_text(encoding='utf-8').strip())
rows=json.loads((root/'results/all_results.json').read_text(encoding='utf-8'))
checks=[]
with localcontext() as c:
 c.prec=40
 for i,model in enumerate(dict.fromkeys(r['model'] for r in rows),1):
  for method in ['Proposed_section','PCA_2D_convex']:
   r=next(r for r in rows if r['model']==model and r['method']==method)
   layers=list(csv.DictReader((root/f'results/{i:02d}_{method}/layers.csv').open(encoding='utf-8-sig')))
   v=sum((Decimal(a['area_m2'])+Decimal(b['area_m2']))*(Decimal(b['s_m'])-Decimal(a['s_m']))/2 for a,b in zip(layers,layers[1:]))
   delta=abs(float(v)-r['volume_m3']);assert delta<1e-12
   checks.append({'model':model,'method':method,'decimal_trapezoid_m3':str(v),'difference_m3':delta})
  d=json.loads((root/f'results/{i:02d}_Voxel_fill/details.json').read_text(encoding='utf-8'))
  assert d['surface_voxels']==d['filled_voxels'] and not d['interior_found']
 for r in rows:
  error=float(abs(Decimal(str(r['volume_m3']))-Decimal(str(r['reference_volume_m3'])))/Decimal(str(r['reference_volume_m3']))*100)
  assert abs(error-r['absolute_relative_error_pct'])<1e-10
(root/'report/independent_numeric_checks.json').write_text(json.dumps({'all_20_errors_recalculated':True,'all_8_sectional_integrals_recalculated':True,'all_4_voxel_interiors_empty':True,'checks':checks},ensure_ascii=False,indent=2),encoding='utf-8')
print('Independent arithmetic checks passed')
