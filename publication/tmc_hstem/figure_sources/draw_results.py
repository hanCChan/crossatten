"""New TMC result layouts generated only from the copied frozen CSV inputs."""
import ast
from style import *

def performance():
 result=rows('final_results.csv');eight=rows('eight_tasks.csv')
 fig,axes=plt.subplots(2,1,figsize=(3.5,3.55),sharey=True)
 fig.subplots_adjust(left=.15,right=.985,bottom=.10,top=.89,hspace=.47)
 labels=[['TMC','TIFS22','Federated','OSU'],['ManyRx\nCR','ManyRx\nCRD','ManySig\nCR','ManySig\nCRD']]
 for p,ax in enumerate(axes):
  group=eight[p*4:p*4+4];x=np.arange(4);hs=[];es=[];hse=[];ese=[]
  for row in group:
   h=next(r for r in result if r['evaluation_entry']==row['evaluation_entry'] and r['task']==row['task'] and r['method']=='HStem')
   e=next(r for r in result if r['evaluation_entry']==row['evaluation_entry'] and r['task']==row['task'] and r['method']==row['strongest_external'])
   hs.append(float(h['accuracy_pct']));es.append(float(e['accuracy_pct']));hse.append(float(h['accuracy_seed_sd_pp']));ese.append(float(e['accuracy_seed_sd_pp']))
  ax.bar(x-.17,hs,.32,color=BLUE,edgecolor=INK,lw=.4,label='HStem',yerr=hse,capsize=2,error_kw={'elinewidth':.7})
  ax.bar(x+.17,es,.32,color='#CCD6DD',edgecolor=GRAY,lw=.6,hatch='///',label='Best external',yerr=ese,capsize=2,error_kw={'elinewidth':.7})
  for i,row in enumerate(group):
   upper=max(hs[i]+hse[i],es[i]+ese[i])
   ax.text(i,upper+3,f"{float(row['external_delta_pp']):+.2f}",ha='center',va='bottom',fontsize=8,color=BLUE if float(row['external_delta_pp'])>0 else ORANGE)
  ax.set(ylim=(0,113),yticks=[0,25,50,75,100],xticks=x,xticklabels=labels[p],ylabel='Accuracy (%)')
  ax.tick_params(axis='x',length=0,labelsize=7.8);tidy(ax)
  panel(ax,'a' if p==0 else 'b','LoRa' if p==0 else 'Wi-Fi')
 handles,labels_=axes[0].get_legend_handles_labels();fig.legend(handles,labels_,ncol=2,loc='upper center',bbox_to_anchor=(.55,1.01),frameon=False,columnspacing=1.1)
 save(fig,'fig4_performance')

def efficiency():
 core=rows('efficiency_core.csv');osu=rows('efficiency_osu.csv');unique={r['method']:r for r in osu}
 fig,axs=plt.subplots(1,3,figsize=(7.16,2.6),gridspec_kw={'width_ratios':[1.27,1,1]})
 fig.subplots_adjust(left=.065,right=.99,top=.82,bottom=.21,wspace=.57)
 ax=axs[0]
 offset={'HStem-A2':(4,-12),'A2-FR':(4,0),'A2-Long-Patch':(4,5),'Federated-Centralized-Contrastive':(2,7),'Ma-Spec-Siamese':(-15,-13),'Shen-TIFS22-Triplet-CIS':(-8,6),'FAN':(4,4),'IB-RFF':(4,5)}
 short={'HStem-A2':'HStem','A2-FR':'FR','A2-Long-Patch':'LP','Federated-Centralized-Contrastive':'Contrastive','Ma-Spec-Siamese':'Ma','Shen-TIFS22-Triplet-CIS':'Triplet'}
 for name,row in unique.items():
  h=name=='HStem-A2';internal=name.startswith('A2-');x=float(row['parameters'])/1e6;y=float(row['overall_equal_location_accuracy_pct'])
  ax.scatter(x,y,s=25 if h else 18,marker='D' if h else ('o' if internal else 's'),facecolor=BLUE if h else ('white' if internal else GRAY),edgecolor=BLUE if h else GRAY,lw=.8,zorder=3)
  ax.annotate(short.get(name,name),xy=(x,y),xytext=offset.get(name,(4,4)),textcoords='offset points',fontsize=7.3,ha='left' if offset.get(name,(4,4))[0]>0 else 'right')
 ax.set(xscale='log',xlim=(.105,40),ylim=(80,99),xlabel='Parameters (million; log scale)',ylabel='OSU accuracy (%)')
 panel(ax,'a','Model footprint');tidy(ax)
 latency=axs[1];memory=axs[2]
 for method,col,marker,ls in [('HStem',BLUE,'o','-'),('FR',ORANGE,'s','--')]:
  points=[next(r for r in core if r['dataset']=='TMC' and r['method']==method and r['batch']==str(b)) for b in [1,128]]
  values=[float(r['p50_batch_ms']) for r in points]
  latency.plot([0,1],values,marker=marker,color=col,linestyle=ls,label=method,ms=4)
  for i,val in enumerate(values):latency.annotate(f'{val:.2f}',(i,val),xytext=(0,5 if method=='HStem' or i==1 else -12),textcoords='offset points',ha='center',fontsize=7.6,color=col)
  off=-.17 if method=='HStem' else .17
  mem=[float(r['peak_allocated_MiB']) for r in points]
  memory.bar(np.array([0,1])+off,mem,.3,color=col if method=='HStem' else '#EBD2BF',edgecolor=col,hatch='' if method=='HStem' else '//',lw=.6)
  for i,val in enumerate(mem):memory.text(i+off,val+15,f'{val:.0f}',ha='center',fontsize=7.5,color=col)
 latency.set(xticks=[0,1],xticklabels=['1','128'],xlim=(-.25,1.25),yscale='log',ylim=(1.2,65),xlabel='Batch size',ylabel='Median batch latency (ms)')
 latency.set_yticks([2,4,8,16,32,64]);latency.set_yticklabels(['2','4','8','16','32','64']);tidy(latency)
 memory.set(xticks=[0,1],xticklabels=['1','128'],ylim=(0,1000),xlabel='Batch size',ylabel='Peak allocated memory (MiB)');tidy(memory)
 panel(latency,'b','TMC latency');panel(memory,'c','TMC memory')
 handles,labels=latency.get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.73,1.01),ncol=2,frameon=False)
 save(fig,'fig5_efficiency')

def ablation():
 data=rows('ablation.csv');depth=[r for r in data if r['phase']=='S60-B'];factor=[r for r in data if r['phase']=='S60-C']
 fig=plt.figure(figsize=(7.16,3.65));gs=fig.add_gridspec(2,2,height_ratios=[1.2,1],left=.075,right=.99,bottom=.12,top=.92,hspace=.76,wspace=.34)
 d=fig.add_subplot(gs[0,0]);x=np.array([int(ast.literal_eval(r['variant'])[0][1:]) for r in depth]);acc=[float(r['accuracy_pct']) for r in depth]
 d.errorbar(x,acc,yerr=[float(r['seed_SD_pp']) for r in depth],color=BLUE,marker='o',ms=3.8,capsize=2,elinewidth=.7)
 d.scatter([4],[acc[2]],s=60,facecolor='none',edgecolor=ORANGE,lw=1.0,zorder=5)
 d.set(xticks=x,xticklabels=[str(xx)+f"\n({float(r['worst_RX_accuracy_pct']):.2f})" for xx,r in zip(x,depth)],xlabel='Tokenizer stages',ylabel='Accuracy (%)',ylim=(97.7,99.0));tidy(d);panel(d,'a','Depth and seed variability')
 matrix=fig.add_subplot(gs[0,1]);matrix.set(xlim=(0,2),ylim=(0,2));matrix.axis('off');panel(matrix,'b','Architecture × training recipe')
 for r in factor:
  model,recipe=ast.literal_eval(r['variant']);ix=0 if recipe=='A' else 1;iy=0 if model=='FR' else 1
  box(matrix,ix,iy,.96,.83,fc=PALE if model=='H4' else LIGHT,ec=BLUE if model=='H4' else GRAY,lw=.7)
  text(matrix,ix+.48,iy+.51,f"{float(r['accuracy_pct']):.2f}%",weight='bold',fontsize=9)
  text(matrix,ix+.48,iy+.22,f"Worst RX {float(r['worst_RX_accuracy_pct']):.2f}%",fontsize=7.5)
 text(matrix,-.05,.42,'FR',ha='right',fontsize=8);text(matrix,-.05,1.42,'HStem',ha='right',fontsize=8)
 text(matrix,.48,-.13,'A: one-view AWGN',fontsize=7.6);text(matrix,1.48,-.13,'A2: two-view physical',fontsize=7.6)
 # Both metrics share percentage units; only accuracy has seed-SD bars.
 ax=fig.add_subplot(gs[1,:]);components=[next(r for r in factor if ast.literal_eval(r['variant'])==('H4','A2'))]+[r for r in data if r['phase']=='S61-D']
 names=['Full A2','No CFO','No channel','No phase','Two-view AWGN'];xx=np.arange(len(components))
 ax.errorbar(xx-.04,[float(r['accuracy_pct']) for r in components],yerr=[float(r['seed_SD_pp']) for r in components],color=BLUE,marker='o',linestyle='none',capsize=2,ms=4,label='Mean accuracy ± seed SD',elinewidth=.7)
 ax.scatter(xx+.04,[float(r['worst_RX_accuracy_pct']) for r in components],color=ORANGE,marker='^',s=23,label='Worst-RX accuracy',zorder=3)
 for i,r in enumerate(components):
  ax.text(i, float(r['worst_RX_accuracy_pct'])-.34,f"{float(r['worst_RX_accuracy_pct']):.2f}",ha='center',va='top',fontsize=7.3,color=ORANGE)
 ax.set(xticks=xx,xticklabels=names,ylim=(92,100),ylabel='Accuracy (%)',xlim=(-.4,4.4));tidy(ax);panel(ax,'c','Physical augmentation components')
 ax.legend(loc='lower left',bbox_to_anchor=(.01,.02),ncol=2,frameon=False,fontsize=7.5)
 save(fig,'fig6_ablation')

def physical():
 hist=rows('cfo_histograms.csv');sites=rows('cfo_sites.csv');office=rows('cfo_office.csv')
 fig,axs=plt.subplots(2,2,figsize=(7.16,3.75),gridspec_kw={'width_ratios':[1,1.1]})
 fig.subplots_adjust(left=.09,right=.99,top=.91,bottom=.13,hspace=.70,wspace=.38)
 for ax,pair,tag in [(axs[0,0],'TX1_TX3','a'),(axs[1,0],'TX6_TX7','b')]:
  device_names=pair.split('_')
  for kind,ls in [('raw','-'),('uniform_150','--')]:
   selected=[r for r in hist if r['pair']==pair and r['condition']==kind]
   xx=np.array([(float(r['bin_left_hz'])+float(r['bin_right_hz']))/2000 for r in selected])
   widths=np.array([(float(r['bin_right_hz'])-float(r['bin_left_hz']))/1000 for r in selected])
   for col,field,name in [(BLUE,'tx_a_mass',device_names[0]),(GRAY,'tx_b_mass',device_names[1])]:
    yy=np.array([float(r[field]) for r in selected])/widths
    ax.plot(xx,yy,color=col,linestyle=ls,lw=.9,label=name.replace('TX','TX ')+(' + CFO' if kind!='raw' else ''))
  ax.set(xlabel='Estimated source CFO (kHz)',ylabel=r'Density (kHz$^{-1}$)');tidy(ax)
  panel(ax,tag,device_names[0].replace('TX','TX ')+' / '+device_names[1].replace('TX','TX '))
  ax.legend(ncol=1,fontsize=7.6,loc='upper right' if pair=='TX1_TX3' else 'upper left',frameon=False,handlelength=1.9)
 ax=axs[0,1]
 # Source CSV schema is retained; resolve semantic columns explicitly.
 filtered=[r for r in sites if r['arm']=='HStem-MHA']
 full_rows=[r for r in rows('efficiency_osu.csv') if r['method']=='HStem-A2']
 for i,site in enumerate(['indoor','outdoor','office']):
  removed=next(r for r in filtered if r['environment']==site)
  full=next(r for r in full_rows if r['location']==site)
  a=float(full['accuracy_mean_pct']);b=float(removed['accuracy_mean_pct'])
  assert abs((b-a)-float(removed['paired_accuracy_delta_mean_pp']))<.00002
  ax.plot([0,1],[a,b],color=GRAY,lw=.8)
  ax.scatter([0],[a],color=BLUE,marker='o',s=20);ax.scatter([1],[b],color=ORANGE,marker='s',s=20)
  ax.annotate(site.capitalize(),(0,a),xytext=(-5,[6,-5,-2][i]),textcoords='offset points',ha='right',fontsize=7.5)
  ax.annotate(f'{b:.2f}%',(1,b),xytext=(5,[-2,-2,5][i]),textcoords='offset points',fontsize=7.5,color=ORANGE)
 ax.set(xticks=[0,1],xticklabels=['Full A2','Without CFO'],xlim=(-.6,1.55),ylim=(55,108),ylabel='HStem accuracy (%)');tidy(ax);panel(ax,'c','Cross-location trade-off')
 ax=axs[1,1]
 # The intervention table uses full_A2_recall_pct and no_CFO_recall_pct.
 for i,r in enumerate(office):
  old=float(r['A2_recall_mean_pct']);new=float(r['no_CFO_recall_mean_pct'])
  ax.plot([old,new],[i,i],color='#BFCAD2',lw=1.3)
  ax.scatter([old],[i],color=BLUE,s=22,marker='o');ax.scatter([new],[i],color=ORANGE,s=22,marker='s')
 labels=[]
 for r in office:
  labels.append(('HStem' if 'HStem' in r['arm'] else 'FR')+' / TX '+r['tx'])
 ax.set(yticks=range(len(office)),yticklabels=labels,xlim=(-2,103),xticks=[0,25,50,75,100],xlabel='Office recall (%)');ax.invert_yaxis();tidy(ax,'x');panel(ax,'d','Device discrimination')
 ax.scatter([],[],color=BLUE,marker='o',label='Full A2');ax.scatter([],[],color=ORANGE,marker='s',label='Without CFO')
 fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.74,1.01),ncol=2,frameon=False,fontsize=7.8)
 save(fig,'fig7_physics')

if __name__=='__main__':
 performance();efficiency();ablation();physical()
 print('Four new result figures exported from frozen CSVs.')
