"""Derive supplemental tables from archived scalar/confusion exports; no inference."""
import ast,csv,hashlib,json,statistics
from collections import defaultdict
from pathlib import Path
from prepare_data import PAPER,ROOT,read,write,tex,method,num

EXTRA={
 'core_domain_metrics.csv':'research/s61_convergence/results/FINAL_CORE/RX_METRICS.csv',
 'cfo_per_seed_site.csv':'research/s52_balance/results/OSU_CFO_ABLATION_PER_SEED_SITE.csv',
 'historical_controls.csv':'paper_handoff/data/HISTORICAL_BN_GELU_RESULTS.csv',
 'efficiency_protocol.json':'research/s61_convergence/results/EFFICIENCY_PROTOCOL.json',
 'baseline_registry.csv':'research/s65_external_audit/results/BASELINE_PAPER_REGISTRY.csv',
}
def table(name,heads,rows,cols=None,wide=True):
 spec=cols or 'l'+'r'*(len(heads)-1)
 start=(r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}'+spec+'@{}}') if wide else r'\begin{tabular}{'+spec+'}'
 lines=[start,r'\toprule',' & '.join(heads)+r' \\',r'\midrule']
 lines+=[' & '.join(map(str,row))+r' \\' for row in rows]
 lines += [r'\bottomrule',r'\end{tabular*}' if wide else r'\end{tabular}'];write(name,lines)

def main():
 manifest=json.loads((PAPER/'data/INPUT_MANIFEST.json').read_text())
 for target,source in EXTRA.items():
  raw=(ROOT/source).read_bytes();(PAPER/'data'/target).write_bytes(raw)
  manifest['inputs'][target]=dict(source=source,sha256=hashlib.sha256(raw).hexdigest(),commit='e75993333b57d3e8ef3c01d5f2c8060028352c13')
 (PAPER/'data/INPUT_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
 groups=defaultdict(list); f1s=defaultdict(lambda:defaultdict(list))
 for r in read(PAPER/'data/core_domain_metrics.csv'):
  dataset='Federated' if r['dataset'].startswith('Fed_') else r['dataset']
  task='Channel' if dataset=='TIFS22' else 'CR' if dataset=='TMC' else r['task']
  groups[dataset,task,r['arm'],int(r['seed'])].append(float(r['accuracy_pct']))
  if dataset=='ManyRx' and r['task']=='CRD':
   cm=json.loads(r['confusion_json']);n=len(cm)
   support=[sum(cm[i])+sum(row[i] for row in cm) for i in range(n)]
   perclass=[2*cm[i][i]/support[i] if support[i] else 0 for i in range(n)]
   f1s[r['arm']][int(r['seed'])].append((float(r['macro_f1_pct']),100*sum(perclass)/10))
 for r in read(PAPER/'data/cfo_per_seed_site.csv'):
  arm='HStem' if r['arm']=='HStem-MHA' else 'FR'
  groups['OSU','Location',arm,int(r['seed'])].append(float(r['paired_A2_accuracy_pct']))
 keys=sorted(set(k[:3] for k in groups));rows=[];records=[]
 for dataset,task,arm in keys:
  seedvals=sorted((k[3],statistics.mean(v)) for k,v in groups.items() if k[:3]==(dataset,task,arm))
  assert len(seedvals)==3,(dataset,task,arm)
  frozen=next(r for r in read(PAPER/'data/final_results.csv') if r['evaluation_entry']==dataset and r['task']==task and r['method']==arm)
  avg=statistics.mean(v for _,v in seedvals);sd=statistics.stdev(v for _,v in seedvals)
  assert abs(avg-float(frozen['accuracy_pct']))<2e-5,(dataset,task,arm,avg)
  assert abs(sd-float(frozen['accuracy_seed_sd_pp']))<2e-5,(dataset,task,arm,sd)
  rows.append([tex(dataset+' / '+task),method(arm),'/'.join(str(s) for s,v in seedvals)]+[num(v,3) for _,v in seedvals]+[f'{avg:.3f}',f'{sd:.3f}'])
  records.append(dict(dataset=dataset,task=task,method=arm,seeds=[s for s,v in seedvals],accuracy=[v for s,v in seedvals],mean=avg,sd=sd))
 table('seeds.tex',['Dataset / task','Method','Seeds','Seed 1','Seed 2','Seed 3','Mean','SD'],rows,cols='lllrrrrr')
 (PAPER/'review/SEED_RECOMPUTATION.json').write_text(json.dumps(records,indent=2)+'\n')
 rows=[]
 for arm,seedgroups in sorted(f1s.items()):
  original=statistics.mean(statistics.mean(v[0] for v in vals) for vals in seedgroups.values())
  fixed=statistics.mean(statistics.mean(v[1] for v in vals) for vals in seedgroups.values())
  rows.append([method(arm),f'{original:.6f}',f'{fixed:.6f}'])
 table('f1_conventions.tex',['Method','Present labels','Fixed 10 classes'],rows,wide=False)
 rows=[]
 for r in read(PAPER/'data/method_counts.csv'):
  rows.append([r['evaluation_entry'],r['qualified_method_configurations'],r['independent_paper_families']])
 table('method_counts.tex',['Entry','Configurations','Paper families'],rows,wide=False)
 costs={r['method']:r for r in read(PAPER/'data/efficiency_osu.csv')}
 rows=[]
 for key,r in sorted(costs.items(),key=lambda t:float(t[1]['parameters'])):
  label={'HStem-A2':'HStem','A2-FR':'CM-LP-FR','A2-Long-Patch':'Long-Patch'}.get(key,method(key))
  rows.append([tex(label),f"{int(r['parameters']):,}",num(float(r['conv_linear_MAC_per_packet'])/1e6,3),num(r['overall_equal_location_accuracy_pct'],3),num(r['batch1_p50_ms'],3),num(r['batch128_p50_ms'],3),num(r['batch1_peak_allocated_MiB'],1),num(r['batch128_peak_allocated_MiB'],1)])
 table('osu_costs.tex',['Method','Parameters','Conv/Linear M','Acc.','B1 ms','B128 ms','B1 MiB','B128 MiB'],rows,cols='lrrrrrrr')
 rows=[]
 for r in read(PAPER/'data/efficiency_core.csv'):
  rows.append([tex(r['dataset']),method(r['method']),r['batch'],r['parameters'],num(float(r['counted_MAC'])/1e6,3),num(r['p50_batch_ms'],3),num(r['p95_batch_ms'],3),num(r['peak_allocated_MiB'],1)])
 table('core_costs.tex',['Dataset','Method','Batch','Parameters','MAC M','p50 ms','p95 ms','MiB'],rows,cols='llrrrrrr')
 rows=[]
 for r in read(PAPER/'data/cfo_sites.csv'):
  arm='HStem' if r['arm']=='HStem-MHA' else 'CM-LP-FR'
  base=next(x for x in read(PAPER/'data/efficiency_osu.csv') if x['method']==('HStem-A2' if arm=='HStem' else 'A2-FR') and x['location']==r['environment'])
  rows.append([arm,r['environment'].capitalize(),num(base['accuracy_mean_pct'],3),num(base['accuracy_seed_sd_pp'],3),num(r['accuracy_mean_pct'],3),num(r['accuracy_seed_sd_pp'],3),f"{float(r['paired_accuracy_delta_mean_pp']):+.3f}"])
 table('cfo_sites.tex',['Method','Location','A2 Acc.','A2 SD','No-CFO Acc.','No-CFO SD',r'$\Delta$ pp'],rows,cols='llrrrrr')
 rows=[]
 for r in read(PAPER/'data/cfo_office.csv'):
  rows.append(['HStem' if r['arm']=='HStem-MHA' else 'CM-LP-FR',r['tx'],num(r['A2_recall_mean_pct'],3),num(r['no_CFO_recall_mean_pct'],3),num(r['no_CFO_recall_seed_sd_pp'],3)])
 table('office_recall.tex',['Method','TX','A2 recall','No-CFO recall','No-CFO SD'],rows,cols='llrrr')
 rows=[]
 for r in read(PAPER/'data/ablation.csv'):
  arm,recipe=ast.literal_eval(r['variant'])
  label={'no_CFO':'A2 without CFO','no_channel':'A2 without channel','no_phase':'A2 without phase','two_view_AWGN':'Two-view AWGN'}.get(arm,arm+' + '+recipe)
  group={'S60-B':'Depth','S60-C':'Structure/training','S61-D':'A2 component'}[r['phase']]
  rows.append([group,tex(label),num(r['accuracy_pct'],3),num(r['seed_SD_pp'],3),num(r['worst_RX_accuracy_pct'],3)])
 table('ablations.tex',['Experiment','Configuration','Acc.','Seed SD','Worst RX'],rows,cols='llrrr')
 rows=[]
 for r in read(PAPER/'data/historical_controls.csv'):
  rows.append([r['arm'],'Development' if r['role']=='dev_val' else 'Confirmation',num(r['acc'],3),num(r['seed_sd_pp'],3),num(r['macro_f1'],3),num(r['worst_rx_acc'],3)])
 table('historical_controls.tex',['Arm','Partition','Accuracy','Seed SD','Macro-F1','Worst RX'],rows,cols='llrrrr')
 print('Supplement: 16 model/task seed summaries verified; cost, CFO and historical tables generated.')
if __name__=='__main__':main()
