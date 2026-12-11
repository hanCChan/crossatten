"""Six restrained, data-bound vector figures at IEEE two-column width."""
import ast, csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

OUT=Path(__file__).resolve().parents[1]
BLUE='#294F6D';ORANGE='#A85F32';GRAY='#626B73';LIGHT='#E8EDF1';INK='#222B33'
plt.rcParams.update({'font.family':'Arial','font.size':9.5,'axes.labelsize':9.5,'axes.titlesize':9.5,
 'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','savefig.facecolor':'white','text.color':INK,'axes.labelcolor':INK,
 'xtick.color':INK,'ytick.color':INK,'lines.linewidth':1.1,'lines.markersize':4})

def rows(rel):
 with (OUT/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(rel):return json.loads((OUT/rel).read_text(encoding='utf-8'))
DATA=load('data/HANDOFF_DATA.json');CAPTIONS={}
def save(fig,name,caption):
 fig.savefig(OUT/'figures'/f'{name}.pdf',bbox_inches=None)
 fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches=None)
 fig.savefig(OUT/'figures'/f'{name}.png',dpi=220,bbox_inches=None)
 CAPTIONS[name]=caption;plt.close(fig)
def panel(ax,text):ax.set_title(text,loc='left',fontweight='bold',pad=8)
def box(ax,x,y,w,h,text,fill='white',edge=GRAY):
 ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=edge,lw=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9.5)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=.8,color=GRAY))

def fig1():
 fig=plt.figure(figsize=(7.16,3.5));ax=fig.add_axes([.025,.06,.95,.88]);ax.axis('off');ax.set(xlim=(0,100),ylim=(0,100))
 ax.text(0,99,'(a) Shared identification pipeline',va='top',fontweight='bold')
 elements=[(0,14,'Aligned IQ\nLoRa / Wi-Fi'),(18,19,'Fixed RF views\n+ shared CNN'),(41,18,'Four-stage\nHStem'),(63,18,'Plain MHA × 2\n4 heads, width 64'),(85,15,'Mean pooling\n+ classifier')]
 for x,w,t in elements:box(ax,x,64,w,21,t,LIGHT if x==41 else 'white')
 for (x,w,_),(xn,_,_) in zip(elements,elements[1:]):arrow(ax,(x+w,74.5),(xn,74.5))
 ax.text(0,53,'(b) Actual hierarchy: positions × channels',fontweight='bold')
 xs=[0,24,44,64,84];ww=[20,16,16,16,16]
 for x,w,t in zip(xs,ww,['Shared CNN','Stage 1','Stage 2','Stage 3','Stage 4']):
  box(ax,x,36,w,10,t,LIGHT)
 for i in range(4):arrow(ax,(xs[i]+ww[i],41),(xs[i+1],41))
 vals=[('LoRa',['8,192 × 32','2,048 × 48','512 × 64','128 × 64','32 × 64']),('WiSig',['256 × 32','128 × 48','64 × 64','32 × 64','32 × 64'])]
 for y,(label,values) in zip([27,17],vals):
  for x,w,v in zip(xs,ww,values):ax.text(x+w/2,y,v,ha='center',va='center')
  ax.text(-.3,y+4.5,label,fontsize=8,color=GRAY)
 ax.text(50,4,'Stages 1–3: Conv1D–BN–GELU     |     Stage 4: affine Conv1D',ha='center',fontsize=9.5)
 save(fig,'fig1_architecture','Frozen HStem architecture. Fixed waveform-specific front ends feed a shared 32-channel CNN, four hierarchical stages and two independent PlainMHA blocks. LoRa and WiSig use different kernels/strides and input lengths; actual dimensions come from FINAL_HSTEM_ACTUAL_MODEL_METADATA.json. The drawing is a schematic, not measured waveform data.')

def fig2():
 fig,(a,b)=plt.subplots(1,2,figsize=(7.16,3.6),gridspec_kw={'width_ratios':[1,1.2]})
 fig.subplots_adjust(left=.145,right=.985,bottom=.30,top=.87,wspace=.65)
 panel(a,'(a) Matched nominal span')
 for y,name,col in [(2,'HStem',BLUE),(1,'Long-Patch',GRAY),(0,'CM-LP-FR',ORANGE)]:
  a.plot([-47,302],[y,y],color=col,lw=3,solid_capstyle='butt')
  a.plot([209,558],[y-.16,y-.16],color=col,lw=1,ls='--')
 a.set(yticks=[0,1,2],yticklabels=['CM-LP-FR','Long-Patch','HStem'],xlabel='Five-view coordinate index',xlim=(-70,580),ylim=(-.6,2.6))
 a.axvspan(209,302,color=LIGHT,zorder=0);a.text(255,2.42,'94-position\noverlap',ha='center',fontsize=8.8)
 fig.text(.145,.055,'Span 350; jump 256.\nFR has 340 active positions.\nGlobal front-end dependence is not bounded.',fontsize=8.5)
 panel(b,'(b) Tokenizer convolution MACs')
 costs=[25.165824,12.582912,4.194304,.524288];colors=[BLUE,'#5C7F99','#9BAFBD','#CCD5DD']
 start=0
 for i,(value,c) in enumerate(zip(costs,colors)):
  b.barh(2,value,left=start,color=c,edgecolor='white',height=.48,label=f'Stage {i+1}');start+=value
 b.barh(1,39.845888,color=ORANGE,height=.48,label='FR at 8,192 positions')
 b.barh(1,2.62144,left=39.845888,color='white',edgecolor=ORANGE,hatch='///',height=.48)
 b.barh(0,2.916352,color=GRAY,height=.48)
 b.text(43.3,2,'42.467',va='center',fontsize=8.7);b.text(43.3,1,'42.467',va='center',fontsize=8.7);b.text(3.7,0,'2.916',va='center',fontsize=8.7)
 b.set(xlabel='Conv1D MACs per packet (million)',yticks=[0,1,2],yticklabels=['Long-Patch','CM-LP-FR','HStem'],xlim=(0,51),ylim=(-.6,2.6))
 fig.text(.61,.055,'HStem: 2,048 → 512 → 128 → 32 positions.\nFR: 39.846M before downsampling.',fontsize=8.5)
 save(fig,'fig2_computation','LoRa control geometry and tokenizer arithmetic. Solid/dashed spans illustrate two neighboring tokens; only the frozen-BN convolution path is local. HStem and FR match 42.467328M tokenizer convolution MACs, output geometry and nominal span; FR has a sparse active support. Long-Patch matches span but has a smaller compute budget. All MAC values exclude shared front-end and attention costs.')

def fig3():
 fig,ax=plt.subplots(figsize=(7.16,3.85));fig.subplots_adjust(left=.24,right=.965,bottom=.14,top=.86)
 labels=['TMC / CR','TIFS22 / Channel','Federated / CR','OSU / Location','ManyRx / CR','ManyRx / CRD','ManySig / CR','ManySig / CRD']
 for i,r in enumerate(DATA['eight_tasks']):
  y=7-i;dataset=r['evaluation_entry'];task=r['task']
  for delta,m,mark,col in [(.19,'HStem','o',BLUE),(0,'FR','s',GRAY),(-.19,r['strongest_external'],'^',ORANGE)]:
   raw=next(x for x in DATA['results'] if (x['evaluation_entry'],x['task'],x['method'])==(dataset,task,m))
   ax.errorbar(raw['accuracy_pct'],y+delta,xerr=raw['accuracy_seed_sd_pp'] or None,fmt=mark,color=col,ms=4.2,capsize=2,lw=.8)
  ax.text(1.035,y,r['strongest_external'].replace('Federated-Centralized-Contrastive','Centralized contrastive').replace('Ma-Spec-Siamese','Ma'),transform=ax.get_yaxis_transform(),va='center',fontsize=8.5)
 ax.set(yticks=range(8),yticklabels=labels[::-1],xlabel='Accuracy (%) — mean ± sample SD of three seeds',xlim=(55,102),ylim=(-.5,7.6))
 ax.grid(axis='x',lw=.4,color='#D8DDE1');ax.set_axisbelow(True)
 for marker,col,label in [('o',BLUE,'HStem'),('s',GRAY,'Matched FR'),('^',ORANGE,'Strongest eligible external')]:ax.plot([],[],marker=marker,color=col,ls='none',label=label)
 ax.legend(loc='lower center',bbox_to_anchor=(.45,1.03),ncol=3,frameon=False,columnspacing=1.2)
 # Leave room for the external-method labels instead of shrinking text.
 fig.subplots_adjust(right=.73)
 save(fig,'fig3_main_results','Eight tasks from five independent datasets (ManyRx and ManySig are WiSig subsets). Points show HStem, internal compute-matched FR, and the strongest eligible local external configuration; error bars are three-seed sample SD after domain/fold averaging, not independent-domain confidence intervals. External identities appear at right. The position scale starts at 55%; this is a point plot, not a truncated bar chart. Published-paper scores are not mixed with local protocol results.')

def fig4():
 fig,axs=plt.subplots(2,2,figsize=(7.16,4.35));fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.93,wspace=.34,hspace=.65)
 osu=[r for r in rows('data/OSU_COMPARISON.csv') if r['location']=='indoor']
 short={'HStem-A2':'HStem','A2-FR':'FR','A2-Long-Patch':'LP','Ma-Spec-Siamese':'Ma','Shen-TIFS22-Triplet-CIS':'Triplet','Federated-Centralized-Contrastive':'Contrastive','FAN':'FAN','IB-RFF':'IB-RFF'}
 for ax,field,xlab,title in [(axs[0,0],'parameters','Parameters (log scale)','(a) OSU parameter efficiency'),(axs[0,1],'batch1_p50_ms','Batch-1 median latency (ms; log scale)','(b) OSU measured latency')]:
  for i,r in enumerate(osu):
   name=short[r['method']];x=float(r[field]);y=float(r['overall_equal_location_accuracy_pct']);col=BLUE if name=='HStem' else ORANGE if name=='Contrastive' else GRAY
   ax.plot(x,y,'o' if name=='HStem' else '^' if name=='Contrastive' else 's',color=col,ms=4)
   offsets={'FAN':(3,-10),'IB-RFF':(3,3),'HStem':(2,-12),'FR':(6,1),'LP':(3,7),'Ma':(-15,4),'Triplet':(-26,-11),'Contrastive':(3,5)}
   if field=='batch1_p50_ms':offsets.update({'HStem':(-32,-15),'FR':(13,-4),'LP':(4,9),'Ma':(8,-20),'IB-RFF':(-2,-13)})
   ax.annotate(name,(x,y),xytext=offsets[name],textcoords='offset points',fontsize=8.6)
  ax.set(xscale='log',xlabel=xlab,ylabel='Accuracy (%)',ylim=(80,99));panel(ax,title);ax.grid(lw=.35,color='#E0E4E7')
 a,b=axs[1];eff=[r for r in rows('data/CORE_EFFICIENCY.csv') if r['dataset']=='TMC' and r['batch']=='128']
 for ax,key,ylabel,title in [(a,'p50_batch_ms','Median batch latency (ms)','(c) TMC, batch 128'),(b,'peak_allocated_MiB','Peak allocated memory (MiB)','(d) TMC, batch 128')]:
  vals=[float(next(r for r in eff if r['method']==m)[key]) for m in ['HStem','FR']]
  ax.bar([0,1],vals,color=[BLUE,GRAY],width=.48)
  for i,v in enumerate(vals):ax.text(i,v+max(vals)*.04,f'{v:.2f}' if key=='p50_batch_ms' else f'{v:.1f}',ha='center',fontsize=9)
  ax.set(xticks=[0,1],xticklabels=['HStem','FR'],ylabel=ylabel,ylim=(0,max(vals)*1.24));panel(ax,title)
 save(fig,'fig4_efficiency','Resource costs use two explicitly separate timing cohorts. Top: all eight OSU methods, synthetic device-resident IQ, RTX 4060 Laptop, FP32; native front ends and Triplet CPU KNN are included. The centralized contrastive baseline is both faster and more accurate than HStem on OSU. Bottom: original S61 TMC batch-128 HStem/FR timing and PyTorch peak allocated memory, raw device-resident IQ to logits. Never pool these different cohort measurements. No energy or mobile-device measurements are claimed.')

def fig5():
 fig,axs=plt.subplots(2,2,figsize=(7.16,4.4));fig.subplots_adjust(left=.10,right=.98,bottom=.15,top=.93,wspace=.65,hspace=.65)
 ab=rows('data/FINAL_ABLATIONS.csv');depth=[r for r in ab if r['phase']=='S60-B']
 for ax,field,title,yl in [(axs[0,0],'accuracy_pct','(a) Matched depth controls','Accuracy (%)'),(axs[0,1],'worst_RX_accuracy_pct','(b) Domain robustness','Worst-RX accuracy (%)')]:
  x=[int(ast.literal_eval(r['variant'])[0][1]) for r in depth];y=[float(r[field]) for r in depth]
  ax.errorbar(x,y,yerr=[float(r['seed_SD_pp']) for r in depth] if field=='accuracy_pct' else None,fmt='o-',color=BLUE,capsize=2)
  ax.set(xticks=[2,3,4,5],xlabel='Tokenizer stages',ylabel=yl);panel(ax,title)
 c=axs[1,0];panel(c,'(c) Structure × training recipe')
 for model,color,marker in [('H4',BLUE,'o'),('FR',ORANGE,'s')]:
  rr=[next(r for r in ab if r['phase']=='S60-C' and ast.literal_eval(r['variant'])==(model,mode)) for mode in ['A','A2']]
  c.errorbar([0,1],[float(r['accuracy_pct']) for r in rr],yerr=[float(r['seed_SD_pp']) for r in rr],fmt=marker+'-',color=color,capsize=2,label='HStem' if model=='H4' else 'FR')
 c.set(xticks=[0,1],xticklabels=['A\none-view AWGN','A2\nphysical / two-view'],ylabel='Accuracy (%)',ylim=(94,100));c.legend(frameon=False,fontsize=8.6)
 d=axs[1,1];panel(d,'(d) A2 component controls')
 component=[next(r for r in ab if r['phase']=='S60-C' and ast.literal_eval(r['variant'])==('H4','A2'))]+[r for r in ab if r['phase']=='S61-D']
 names=['Full A2','No CFO','No channel','No phase','Two-view AWGN']
 d.errorbar([float(r['accuracy_pct']) for r in component],range(5),xerr=[float(r['seed_SD_pp']) for r in component],fmt='o',color=BLUE,capsize=2)
 d.set(yticks=range(5),yticklabels=names,xlabel='Accuracy (%)',xlim=(96,99.2));d.invert_yaxis()
 save(fig,'fig5_ablation','Final-recipe TMC development evidence. Depth candidates vary widths/kernels/grouping to approximately match resources, so this is depth plus allocation, not a pure depth intervention. Error bars are three-seed sample SD; worst-RX points have no invented interval. A2 helps both architectures, with a larger gain for FR (no superadditive synergy claim). Single-component controls retain the reported higher mean accuracy without CFO. A and A2 differ in view exposure; no equal-training-compute claim is made.')

def fig6():
 fig,(a,b)=plt.subplots(1,2,figsize=(7.16,3.2));fig.subplots_adjust(left=.12,right=.98,bottom=.18,top=.80,wspace=.50)
 current=rows('sources/research/s52_balance/results/OSU_CFO_ABLATION_SITE_SUMMARY.csv')
 overall=next(r for r in DATA['results'] if r['evaluation_entry']=='OSU' and r['method']=='HStem')
 cells=[r for r in current if r['arm']=='HStem-MHA']
 cells.sort(key=lambda r:r['location'])
 total=next(r for r in rows('sources/research/s52_balance/results/OSU_CFO_ABLATION_SUMMARY.csv') if r['arm']=='HStem-MHA')
 labels=['Indoor','Outdoor','Office','Overall'];nocfo=[float(r['accuracy_mean_pct']) for r in cells]+[float(total['accuracy_mean_pct'])]
 full=[float(r['accuracy_mean_pct'])-float(r['paired_accuracy_delta_mean_pp']) for r in cells]+[overall['accuracy_pct']]
 for i,(x,y) in enumerate(zip(full,nocfo)):
  a.plot([x,y],[i,i],color='#B8C1C9',lw=1.2);a.plot(x,i,'o',color=BLUE);a.plot(y,i,'s',color=ORANGE)
 a.set(yticks=range(4),yticklabels=labels,xlabel='Accuracy (%)',xlim=(0,105));a.invert_yaxis();panel(a,'(a) HStem: environment tradeoff')
 devices=rows('sources/research/s52_balance/results/OSU_CFO_ABLATION_OFFICE_TX1_TX7.csv')
 for i,r in enumerate(devices):
  x,y=float(r['A2_recall_mean_pct']),float(r['no_CFO_recall_mean_pct']);b.plot([x,y],[i,i],color='#B8C1C9',lw=1.2);b.plot(x,i,'o',color=BLUE);b.plot(y,i,'s',color=ORANGE)
 b.set(yticks=range(4),yticklabels=['HStem / TX1','HStem / TX7','FR / TX1','FR / TX7'],xlabel='Office recall (%)',xlim=(0,105));b.invert_yaxis();panel(b,'(b) Device-specific intervention')
 handles=[plt.Line2D([],[],marker='o',color=BLUE,ls='none',label='Full A2'),plt.Line2D([],[],marker='s',color=ORANGE,ls='none',label='A2 without CFO')]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.99),ncol=2,frameon=False)
 save(fig,'fig6_cfo_tradeoff','Post-hoc OSU mechanism experiment: six registered 200-epoch fits, all three fixed seeds retained. CFO removal raises HStem office accuracy by 16.250 pp and TX1/TX7 recall to 100%, but reduces outdoor accuracy by 31.750 pp and overall accuracy by 8.500 pp. Lines connect paired treatment means, not temporal trajectories. This intervention concerns this fixed protocol and does not prove that CFO is the only cause of errors. Seed variability is supplied in the underlying tables; this panel displays means. The frozen main table remains unchanged.')

if __name__=='__main__':
 for draw in (fig1,fig2,fig3,fig4,fig5,fig6):draw()
 (OUT/'figures/CAPTIONS.json').write_text(json.dumps(CAPTIONS,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print('Six PDF/SVG/PNG figures exported; no raster artists used in vector files.')
