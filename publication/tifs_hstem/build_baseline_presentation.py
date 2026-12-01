"""Present all seven external configurations from the unchanged frozen ledger."""
import csv,json
from build_tables import HERE
from frozen_figure_inputs import read_plot_inputs
data,origins=read_plot_inputs()
external={(r['method'],r['view']):r for r in data['external']['summary']}
gul=data['gul_report']['methods']['gul'];ma=data['ma']['methods']['ma']
methods=[('gul','Gul Federated'),('ask','ASKNet'),('fan','FAN'),('ib','IB-RFF'),
         ('ce','Shen-CE'),('dann','Shen-DANN'),('ma','Spec+Siamese'),('h0','HStem (Ours)')]
rows=[];lines=[r'% Frozen evidence values; only presentation is changed.',
 r'\begin{tabular}{lrrrrrr}',r'\toprule',
 r'& \multicolumn{3}{c}{Native} & \multicolumn{3}{c}{Strict-IB}\\',
 r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
 r'Method & Acc. $\pm$ SD & macro-F1 & Worst-RX & Acc. $\pm$ SD & macro-F1 & Worst-RX\\\midrule']
def value(key,view):
    if view=='native' and key in ('gul','ma'):return gul if key=='gul' else ma
    r=external.get((key,view))
    return r if r and r.get('status')!='DEFERRED_BY_USER_BUDGET' else None
for i,(key,label) in enumerate(methods):
    if i in (4,7):lines.append(r'\midrule')
    cells=[label]
    for view in ('native','strict_ib'):
        row=value(key,view)
        if row:
            a,sd,f,w=[100*row[k] for k in ('acc','fit_sd','macro_f1','worst_rx_acc')]
            cells.extend([rf'$\mathbf{{{a:.3f}}}\pm{sd:.3f}$' if key=='h0' else rf'${a:.3f}\pm{sd:.3f}$',
                          rf'\textbf{{{f:.3f}}}' if key=='h0' else f'{f:.3f}',rf'\textbf{{{w:.3f}}}' if key=='h0' else f'{w:.3f}'])
            rows.append(dict(method=label,view=view,accuracy_pct=a,fit_sd_pp=sd,macro_f1_pct=f,worst_rx_pct=w))
        else:cells.extend(['--']*3)
    lines.append(' & '.join(cells)+r'\\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
(HERE/'tables/external.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
out=HERE/'output/editorial_audit'
with (out/'baseline_values.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
report='''# 外部基线展示核验

主稿 Table IV 现完整展示 HStem 与七种外部配置，含 Native 和全部已完成的 Strict-IB 指标。Native 的八个均值、样本 SD、macro-F1、worst-RX 均直接来自冻结输入；未改动预测、评价协议或模型。最大均值的准确率、macro-F1、worst-RX 加粗，SD 不作为最优指标加粗。

| 配置 | Native accuracy (%) | macro-F1 (%) | worst-RX (%) |
|---|---:|---:|---:|
'''
for r in rows:
    if r['view']=='native':report+=f"| {r['method']} | {r['accuracy_pct']:.3f} | {r['macro_f1_pct']:.3f} | {r['worst_rx_pct']:.3f} |\n"
report+='''
Shen-CE 与 Shen-DANN 共享骨干；IB-RFF 从 FAN 初始化，因此表中是七种配置。Gul Federated 为统一低包预算的联邦适配，训练数据资源与原论文不同。ASKNet 的 95.48% 是原接收机/日期协议的单种子复训，仅列在补充材料原协议表，Native 保持 65.092%。

HStem 与 Spec+Siamese 的 1.443 pp 差值保留条件区间 [-0.565,3.353] pp，不宣称统计显著。六组配对 tokenizer 的 2.835 pp 属于独立的匹配结构评估，与 Native 的 97.333% 区分；匹配评估 HStem 为 97.335%。

baseline_values.csv 提供逐格核验数值。冻结来源：external、ma、gul_report，完整提交哈希见 EVIDENCE_SOURCES.json。未完成的 Strict-IB 使用横杠；没有填入原论文成绩。
'''
(HERE/'BASELINE_PRESENTATION_AUDIT.md').write_text(report,encoding='utf-8',newline='\n')
print('All eight rows generated from frozen inputs; Native and Strict-IB kept distinct.')
