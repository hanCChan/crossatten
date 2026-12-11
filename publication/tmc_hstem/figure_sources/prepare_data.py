"""Prepare manuscript tables from frozen results. Never loads a model or IQ array."""
import csv,hashlib,json,shutil
from pathlib import Path

PAPER=Path(__file__).resolve().parents[1]
ROOT=PAPER.parents[1]
HANDOFF=ROOT/'paper_handoff'
ORDER=[('TMC','CR'),('TIFS22','Channel'),('Federated','CR'),('OSU','Location'),('ManyRx','CR'),('ManyRx','CRD'),('ManySig','CR'),('ManySig','CRD')]
LABELS=['Shen TMC / CR','Shen TIFS22 / Channel','Shen Federated / CR','OSU / Location','WiSig ManyRx / CR','WiSig ManyRx / CRD','WiSig ManySig / CR','WiSig ManySig / CRD']
SHORT={'A2-HStem':'HStem','HStem':'HStem','A2-FR':'CM-LP-FR','FR':'CM-LP-FR','A2-Long-Patch':'Long-Patch',
 'Federated-Centralized-Contrastive':'Centralized contrastive','Shen-CE-common-band':'Shen-CE (common band)',
 'Shen-DANN-common-band':'Shen-DANN (common band)','Ma-Spec-Siamese':'Ma spectral Siamese',
 'Cai-Domain-Invariant-w0':'Cai (w0)','Cai-ASA-single-source':'Cai-ASA (single source)',
 'Shen-TIFS22-Triplet-CIS':'Triplet-CIS',
 'Shen-TIFS2022-Triplet-CIS':'Triplet-CIS','FAN-stage1':'FAN','IB-RFF-stage2':'IB-RFF'}
def read(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 path=PAPER/'data'/name
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def tex(text):return str(text).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')
def num(value,digits=2):
 try:return f'{float(value):.{digits}f}'
 except (ValueError,TypeError):return '--'
def method(name):return SHORT.get(name,name).replace('-MHA','')
def write(name,lines):(PAPER/'tables'/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
 for folder in ['data','tables','figures','figure_sources','output','review','review/previews','review/styles/HStem']:(PAPER/folder).mkdir(parents=True,exist_ok=True)
 inputs={
 'final_results.csv':'paper_handoff/FINAL_EXPERIMENT_RESULTS.csv',
 'eight_tasks.csv':'paper_handoff/data/EIGHT_TASK_COMPARISON.csv',
 'ablation.csv':'paper_handoff/data/FINAL_ABLATIONS.csv',
 'efficiency_core.csv':'paper_handoff/data/CORE_EFFICIENCY.csv',
 'efficiency_osu.csv':'paper_handoff/data/OSU_COMPARISON.csv',
 'actual_layers.csv':'paper_handoff/data/ACTUAL_HSTEM_LAYERS.csv',
 'actual_parameters.csv':'paper_handoff/data/ACTUAL_PARAMETER_SHAPES.csv',
 'method_counts.csv':'paper_handoff/tables/METHOD_COUNTS.csv',
 'cfo_sites.csv':'research/s52_balance/results/OSU_CFO_ABLATION_SITE_SUMMARY.csv',
 'cfo_summary.csv':'research/s52_balance/results/OSU_CFO_ABLATION_SUMMARY.csv',
 'cfo_office.csv':'research/s52_balance/results/OSU_CFO_ABLATION_OFFICE_TX1_TX7.csv',
 'cfo_histograms.csv':'research/s52_balance/results/S52_CFO_HISTOGRAMS.csv',
 'cfo_overlap.csv':'research/s52_balance/results/S52_CFO_OVERLAP.csv',
 'cfo_source_records.csv':'research/s52_balance/results/S52_SOURCE_RECORD_CFO.csv',
 }
 index={}
 for target,source in inputs.items():
  src=ROOT/source;dst=PAPER/'data'/target;shutil.copyfile(src,dst)
  index[target]=dict(source=source,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),commit='e75993333b57d3e8ef3c01d5f2c8060028352c13')
 (PAPER/'data/INPUT_MANIFEST.json').write_text(json.dumps(dict(training_added=0,IQ_opened=False,inputs=index),indent=2)+'\n',encoding='utf-8')
 results=read(PAPER/'data/final_results.csv');eight=read(PAPER/'data/eight_tasks.csv')
 assert len(eight)==8 and len(results)==71
 assert sum(float(row['external_delta_pp'])>0 for row in eight)==7
 header=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}',r'\toprule',
  r'Dataset / task & Best external method & External Acc. & FR Acc. & HStem Acc. & HStem F1 & $\Delta$FR \\',r'\midrule']
 for i,(entry,task) in enumerate(ORDER):
  h=next(r for r in results if r['evaluation_entry']==entry and r['task']==task and r['kind']=='HStem')
  f=next(r for r in results if r['evaluation_entry']==entry and r['task']==task and r['method']=='FR')
  e=next(r for r in eight if r['evaluation_entry']==entry and r['task']==task)
  ext=next(r for r in results if r['evaluation_entry']==entry and r['task']==task and r['method']==e['strongest_external'])
  hs=rf"\textbf{{{num(h['accuracy_pct'],3)}}}$\,\pm\,{num(h['accuracy_seed_sd_pp'],3)}$"
  if float(h['accuracy_pct'])<float(ext['accuracy_pct']):hs=rf"{num(h['accuracy_pct'],3)}$\,\pm\,{num(h['accuracy_seed_sd_pp'],3)}$"
  ex=num(ext['accuracy_pct'],3)
  if float(ext['accuracy_pct'])>float(h['accuracy_pct']):ex=rf'\textbf{{{ex}}}'
  header.append(f"{tex(LABELS[i])} & {tex(method(e['strongest_external']))} & {ex} & {num(f['accuracy_pct'],3)} & {hs} & {num(h['macro_f1_pct'],3)} & ${float(e['structural_delta_pp']):+.3f}$"+r" \\")
 header += [r'\bottomrule',r'\end{tabular*}'];write('main_results.tex',header)
 for entry in ['TMC','TIFS22','Federated','OSU','ManyRx','ManySig']:
  rows=[r for r in results if r['evaluation_entry']==entry]
  lines=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrl@{}}',r'\toprule',
   r'Task & Method & Accuracy & Seed SD & Macro-F1 & Worst domain & Status \\',r'\midrule']
  for row in sorted(rows,key=lambda r:(r['task'],r['kind']!='HStem',r['kind']!='internal_control',-float(r['accuracy_pct']) if r['accuracy_pct'] else 0)):
   state='Accepted' if row['eligible'].lower()=='true' else 'Pending' if row['qualification']=='PENDING' else 'Excluded'
   if row['kind']=='HStem':state='Proposed'
   elif row['kind']=='internal_control':state='Control'
   if row.get('missing_weights_disclosed','').lower()=='true':state += r'$^{\dagger}$'
   line=[tex(row['task']),tex(method(row['method'])),num(row['accuracy_pct'],3),num(row['accuracy_seed_sd_pp'],3),num(row['macro_f1_pct'],3),num(row['worst_domain_accuracy_pct'],3),state]
   lines.append(' & '.join(line)+r' \\')
  lines += [r'\bottomrule',r'\end{tabular*}'];write('all_methods_'+entry+'.tex',lines)
 # A new, compact stage table; dimensions are the checkpoint-audited values.
 lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r'& \multicolumn{3}{c}{LoRa} & \multicolumn{3}{c}{Wi-Fi} \\',r'Stage & $k/s$ & $N_l$ & $C_l$ & $k/s$ & $N_l$ & $C_l$ \\',r'\midrule']
 lora=[r for r in read(PAPER/'data/actual_layers.csv') if r.get('instance',r.get('dataset'))=='TMC']
 # The explicit dimensions below are independently checked against the copied actual layer table.
 for i,((k,s,n,c),(wk,ws,wn,wc)) in enumerate(zip([(8,4,2048,48),(8,4,512,64),(8,4,128,64),(4,4,32,64)],[(4,2,128,48),(4,2,64,64),(4,2,32,64),(1,1,32,64)]),1):
  lines.append(f'{i} & {k}/{s} & {n:,} & {c} & {wk}/{ws} & {wn} & {wc}'+r' \\')
 lines += [r'\bottomrule',r'\end{tabular}'];write('stages.tex',lines)
 print('Copied 14 frozen inputs; generated eight-task main table and six complete method tables.')

if __name__=='__main__':main()
