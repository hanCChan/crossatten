"""Traditional journal figures from immutable evidence; no synthetic observations."""
from datetime import datetime,timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,NullFormatter
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np
from build_tables import HERE
from frozen_figure_inputs import read_plot_inputs as read_inputs
from paper_style import WIDTH,COLUMN,INK,GRAY,TEAL,OCHRE,BLUE,METHOD_COLORS,apply_style
from figure_policy import can_generate

RECEIVERS=(('b200_mini_1','B200-mini-1'),('pluto_1','Pluto-1'),('rtl_2','RTL-2'),('rtl_5','RTL-5'),('rtl_7','RTL-7'),
           ('b210_1','B210-1'),('rtl_1','RTL-1'),('rtl_3','RTL-3'),('rtl_6','RTL-6'),('rtl_9','RTL-9'))
METHODS=(('h0','HStem','o'),('ma','Ma Spec+Siamese','s'),('dann','Shen-DANN','^'),('ce','Shen-CE','D'))
ARMS=(('P0','Patch-Lite','s'),('LP','Long-Patch','^'),('H0','HStem','o'))
OUT=HERE/'output/clarity_refinement'

def axes(ax,xlabel=None,ylabel=None):
    for spine in ax.spines.values():spine.set_visible(True);spine.set_linewidth(.75)
    ax.tick_params(which='both',direction='in',top=True,right=True,length=3)
    ax.grid(True,color='#e1e4e8',lw=.45)
    if xlabel:ax.set_xlabel(xlabel)
    if ylabel:ax.set_ylabel(ylabel)

def panel(ax,label):
    ax.text(.5,-.32,label,transform=ax.transAxes,ha='center',va='top',fontsize=9.5)

def export(fig,stem):
    target=HERE/'figures'/stem
    for legend in [*fig.legends,*[a.get_legend() for a in fig.axes if a.get_legend()]]:
        legend.get_frame().set_linewidth(.55)
    if can_generate(stem):
        fig.savefig(target.with_suffix('.pdf'),metadata={'CreationDate':datetime(2026,11,30,tzinfo=timezone.utc)})
        fig.savefig(target.with_suffix('.svg'),metadata={'Date':'2026-11-30'})
        dest=OUT/'600dpi';dest.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest/(stem+'.png'),dpi=600)
    plt.close(fig)

def receiver_performance(data):
    records=data['ma']['methods'];pos=np.arange(10)
    fig,(top,delta)=plt.subplots(2,1,figsize=(WIDTH,2.85),sharex=True,gridspec_kw={'height_ratios':[1.4,1.2]})
    fig.subplots_adjust(left=.083,right=.99,bottom=.19,top=.87,hspace=.24)
    for (method,label,marker),offset in zip(METHODS,[-.24,-.08,.08,.24]):
        y=[100*records[method]['receiver_accuracy'][rx] for rx,_ in RECEIVERS]
        top.scatter(pos+offset,y,marker=marker,s=22,facecolors='white',edgecolors=METHOD_COLORS[method],linewidths=1.1,label=label,zorder=4)
    allvalues=[100*v for m in records.values() for v in m['receiver_accuracy'].values()]
    low=5*np.floor((min(allvalues)-1)/5)
    top.set(ylim=(low,101.0),yticks=np.arange(low,101,5),xlim=(-.55,9.55))
    axes(top,ylabel='Accuracy (%)')
    top.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=4,handletextpad=.35,columnspacing=1.2,borderpad=.35)
    for x,name in [(2,'Held in fold 0'),(7,'Held in fold 1')]:top.text(x,low+.65,name,ha='center',fontsize=8.5,color=INK)
    differences=[100*(records['h0']['receiver_accuracy'][r]-records['ma']['receiver_accuracy'][r]) for r,_ in RECEIVERS]
    colors=[TEAL if v>=0 else OCHRE for v in differences]
    delta.axhline(0,color=INK,lw=.8);delta.vlines(pos,0,differences,colors=colors,lw=1)
    delta.scatter(pos,differences,c=colors,marker='D',s=20,zorder=4)
    labels=['B200-\nmini-1' if v=='B200-mini-1' else v for _,v in RECEIVERS]
    delta.set(ylim=(-10.5,12),yticks=[-6,0,6],xticks=pos,xticklabels=labels)
    axes(delta,ylabel='Accuracy\ndifference (pp)')
    annotations=[]
    for x,y in enumerate(differences):
        annotations.append(delta.annotate(f'{y:+.2f}'.replace('-','−'),(x,y),xytext=(0,3 if y>=0 else -3),
            textcoords='offset points',ha='center',va='bottom' if y>=0 else 'top',fontsize=8.5,color=INK))
    for ax in (top,delta):ax.axvline(4.5,color=GRAY,lw=.75,ls='--')
    delta.tick_params(axis='x',labelsize=8.5)
    top.text(.012,1.035,'(a)',transform=top.transAxes,va='bottom',fontsize=9.5)
    delta.text(.012,1.035,'(b)',transform=delta.transAxes,va='bottom',fontsize=9.5)
    # Check the actual rendered label boxes, including both problematic RXs.
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=delta.get_window_extent(renderer)
    gaps=[]
    for annotation in annotations:
        box=annotation.get_window_extent(renderer)
        assert bounds.contains(box.x0,box.y0) and bounds.contains(box.x1,box.y1),(annotation.get_text(),box,bounds)
        gaps.append(dict(text=annotation.get_text(),minimum_border_gap_pt=min(box.y0-bounds.y0,bounds.y1-box.y1)*72/fig.dpi))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'receiver_annotation_bounds.json').write_text(json.dumps(gaps,indent=2)+'\n',encoding='utf-8')
    export(fig,'receiver_performance')

def efficiency(data):
    cost=data['gul_cost']['rows'];means=data['ma']['methods']
    fig,(param,rate)=plt.subplots(2,1,figsize=(COLUMN,3.05),sharey=True)
    fig.subplots_adjust(left=.18,right=.97,bottom=.14,top=.91,hspace=.70)
    for method,label,marker in METHODS:
        y=100*means[method]['acc'];color=METHOD_COLORS[method]
        row=cost.get(method)
        n=row['params'] if row else next(r['params'] for r in data['external_cost']['rows'] if (r['method'],r['view'])==(method,'native'))
        param.scatter(n,y,c=color,marker=marker,s=26,zorder=4)
        offset={'h0':(5,0),'ma':(-5,0),'dann':(-5,6),'ce':(-5,0)}[method]
        param.annotate('Ma' if method=='ma' else label,(n,y),xytext=offset,textcoords='offset points',
            ha='right' if offset[0]<0 else 'left',fontsize=8.5,va='center',color=TEAL if method=='h0' else INK,
            fontweight='semibold' if method=='h0' else 'normal')
        if row:
            x=row['batches']['128']['packets_per_second'];rate.scatter(x,y,c=color,marker=marker,s=26,zorder=4)
            rate.annotate('Ma' if method=='ma' else label,(x,y),xytext=(-5,0) if method=='h0' else (5,0),textcoords='offset points',ha='right' if method=='h0' else 'left',fontsize=8.5,va='center',color=TEAL if method=='h0' else INK,fontweight='semibold' if method=='h0' else 'normal')
    param.set(xscale='log',xlim=(8e4,4e7),ylim=(92.6,99.6),yticks=[93,95,97,99],xticks=[1e5,1e6,1e7],xticklabels=['100k','1M','10M'])
    param.xaxis.set_minor_formatter(NullFormatter());axes(param,'Full-model parameters','Accuracy (%)')
    rate.set(xlim=(3400,9300),xticks=[4000,6000,8000]);rate.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x/1000:g}k'))
    axes(rate,'Throughput (packets/s)','Accuracy (%)')
    param.text(.5,1.04,'(a) Ma/HStem parameters: 104×',transform=param.transAxes,ha='center',va='bottom',fontsize=9.5)
    rate.text(.5,1.04,'(b) 1.96× throughput',transform=rate.transAxes,ha='center',va='bottom',fontsize=9.5)
    export(fig,'native_efficiency')

def paired_tokenizers(data):
    summary={r['arm']:r for r in data['structure']['summary']}
    c=next(r for r in data['structure']['paired_comparisons'] if (r['a'],r['b'])==('H0','LP'))
    fit=np.asarray([summary[k]['fit_accuracies_pct'] for k,_,_ in ARMS]);assert np.allclose(fit[2]-fit[1],c['fit_deltas_pp'])
    fig,(left,right)=plt.subplots(1,2,figsize=(WIDTH,2.48),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.075,right=.985,bottom=.28,top=.86,wspace=.32)
    for n,row in enumerate(fit.T):left.plot(range(3),row,color=TEAL if n<3 else OCHRE,lw=.8,ls='-' if n<3 else '--',alpha=.65,zorder=2)
    for x,(arm,name,marker) in enumerate(ARMS):
        color=METHOD_COLORS[arm];left.scatter([x]*6,fit[x],marker=marker,s=22,facecolors='white',edgecolors=color,lw=.9,zorder=4)
        mean=summary[arm]['accuracy_pct'];left.scatter(x,mean,s=48,c=color,marker=marker,edgecolor='white',lw=.6,zorder=5)
        left.text(x,99.35,f'{mean:.3f}%',ha='center',va='center',fontsize=8.5,color=TEAL if arm=='H0' else INK,
            fontweight='semibold' if arm=='H0' else 'normal')
    left.set(xticks=range(3),xticklabels=['Patch-Lite','Long-Patch','HStem'],xlim=(-.35,2.35),ylim=(90.3,100.25),yticks=[91,93,95,97,99]);axes(left,ylabel='RX-equal accuracy (%)')
    left.legend(handles=[Line2D([],[],c=TEAL,lw=1,label='Fold 0'),Line2D([],[],c=OCHRE,ls='--',lw=1,label='Fold 1')],loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,borderpad=.3)
    right.axvline(0,color=INK,lw=.9);right.axhline(5.8,color=GRAY,lw=.55)
    for i,value in enumerate(c['fit_deltas_pp']):right.scatter(value,i,edgecolors=TEAL if i<3 else OCHRE,marker='o' if i<3 else 's',facecolors='white',s=24,zorder=4)
    low,high=c['conditional_rx_ci95_pp'];mean=c['mean_delta_pp']
    right.errorbar(mean,7,xerr=[[mean-low],[high-mean]],fmt='D',c=TEAL,capsize=3,ms=5,lw=1.2)
    right.text(5.65,7,f'+{mean:.3f} pp',ha='right',va='center',color=TEAL,fontsize=8.5)
    right.set(ylim=(8.0,-.65),xlim=(-.25,5.9),yticks=[0,1,2,3,4,5,7],yticklabels=['F0 / 201','F0 / 202','F0 / 203','F1 / 201','F1 / 202','F1 / 203','RX mean'],xticks=[0,1,2,3,4,5])
    axes(right,'HStem − Long-Patch (pp)');panel(left,'(a) Six paired training runs');panel(right,'(b) Conditional 95% RX interval')
    export(fig,'paired_tokenizers')

def mechanism(data):
    fig,(left,right)=plt.subplots(1,2,figsize=(WIDTH,2.52),gridspec_kw={'width_ratios':[1.08,1]})
    fig.subplots_adjust(left=.235,right=.985,bottom=.28,top=.86,wspace=.38)
    lookup={r['contrast']:r for r in data['kernel_controls']['contrasts'] if r['role']=='dev_val'}
    contrasts=[('S1-P0','Round-trip kernel',GRAY,'s'),('H1-S1','Expanded kernel','#E49A25','^'),('H0-S2','BN vs. channel affine',TEAL,'o'),('S2-H2','Restore channel affine','#7E2F8E','D')]
    for i,(key,name,c,m) in enumerate(contrasts):
        r=lookup[key];mean=r['mean_delta_pp'];lo,hi=r['ci95_pp'];left.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt=m,color=c,capsize=3,ms=4.8,lw=1.3)
        left.text(mean,i-.19,f'{mean:+.3f}',ha='center',color=INK,fontsize=8.5)
    left.axvline(0,c=INK,lw=.8);left.set(ylim=(3.55,-.55),xlim=(-.1,1.45),xticks=[0,.5,1],yticks=range(4),yticklabels=[r[1] for r in contrasts]);axes(left,'Accuracy change (pp)')
    f=data['factorial']['A'];cells={r['arm']:r['accuracy_pct'] for r in f['dev_summary']}
    for label,keys,color,marker,ls in [('With BN',('LA','H0'),TEAL,'o','-'),('Without BN',('H2_LA','H2'),OCHRE,'s','--')]:
        y=[cells[k] for k in keys];right.plot([0,1],y,color=color,marker=marker,mfc='white',ms=4.8,lw=1.3,ls=ls,label=label)
        for x,value in enumerate(y):right.annotate(f'{value:.3f}',(x,value),xytext=(0,7 if label=='Without BN' and x==0 or label=='With BN' and x==1 else -14),textcoords='offset points',ha='center',fontsize=8.5,color=INK)
    right.set(xlim=(-.23,1.23),ylim=(95.75,98.0),xticks=[0,1],xticklabels=['No GELU','GELU'],yticks=[96,96.5,97,97.5]);axes(right,ylabel='RX-equal accuracy (%)')
    right.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=8.5,borderpad=.3,columnspacing=.8,handlelength=1.4)
    right.text(.5,.90,'Interaction = +1.350 pp',transform=right.transAxes,ha='center',fontsize=8.5)
    panel(left,'(a) Kernel and normalization effects');panel(right,'(b) BN × GELU interaction')
    export(fig,'mechanism_ablations')

def confusion(data=None):
    records=json.loads((HERE/'figure_data/confusion_native.json').read_text())['matrices']
    height=5.85;side=2.4
    fig=plt.figure(figsize=(WIDTH,height))
    axs=[fig.add_axes([x,y,side/WIDTH,side/height]) for y in (.545,.06) for x in (.073,.515)]
    im=None
    for ax,(method,label,tag) in zip(axs,[('ce','Shen-CE','a'),('dann','Shen-DANN','b'),('ma','Ma Spec+Siamese','c'),('h0','HStem','d')]):
        r=records[method];v=np.asarray(r['row_normalized_pct'])
        im=ax.pcolormesh(np.arange(11)-.5,np.arange(11)-.5,v,cmap='Blues',norm=Normalize(0,100),edgecolors='#e8eef4',linewidth=.20,rasterized=False)
        ax.set(xticks=range(10),xticklabels=range(31,41),yticks=range(10),yticklabels=range(31,41),xlim=(-.5,9.5),ylim=(9.5,-.5))
        ax.tick_params(top=False,right=False,length=2,labelsize=8.5,pad=2);ax.grid(False)
        for i in range(10):
            for j in range(10):
                if i==j or v[i,j]>=.5:ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if v[i,j]>55 else '#162638')
        if tag in ('c','d'):ax.set_xlabel('Predicted TX',fontsize=9.5,labelpad=2)
        ax.set_ylabel('True TX',fontsize=9.5,labelpad=2)
        ax.set_title(f'({tag}) {label} · {r["accuracy_pct"]:.3f}%',fontsize=9,pad=5,fontweight='semibold')
    cax=fig.add_axes([.91,.2,.013,.63]);bar=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100]);bar.set_label('Row-normalized predictions (%)',fontsize=9.5)
    cax.tick_params(labelsize=8.5)
    bar.solids.set_rasterized(False)
    export(fig,'confusion_matrices')

def geometry(data):
    rows=data['geometry']['geometry'];fig=plt.figure(figsize=(WIDTH,4.0))
    grid=fig.add_gridspec(2,6,left=.08,right=.985,bottom=.20,top=.91,hspace=.68,wspace=1.05,height_ratios=[1,1.35])
    top=[fig.add_subplot(grid[0,2*i:2*i+2]) for i in range(3)]
    styles=[('P0','Patch-Lite','s','--'),('S1','Round-trip kernel','D',':'),('H1','Expanded kernel','^','-.'),('H0','HStem','o','-')]
    for ax,(metric,label) in zip(top,[('tx_to_within_class_ratio',r'(a) $J_w$'),('tx_to_rx_centroid_ratio',r'(b) $J_c$'),('conditional_rx',r'(c) $D_{\mathrm{RX}|\mathrm{TX}}$')]):
        for arm,name,marker,ls in styles:
            y=[np.mean([r[metric] for r in rows if (r['arm'],r['layer'])==(arm,layer)]) for layer in ('tokens','pre_mha','final')]
            ax.plot(range(3),y,c=METHOD_COLORS[arm],marker=marker,ms=4.3,mfc='white',lw=1.3,ls=ls,label=name)
            if metric=='tx_to_within_class_ratio' and arm in ('H0','P0'):ax.annotate(f'{y[-1]:.3f}',(2,y[-1]),xytext=(-4,5 if arm=='H0' else -11),textcoords='offset points',ha='right',fontsize=8.5,c=INK)
        ax.set(xticks=range(3),xticklabels=['Tokens','Pre-MHA','Final'],xlim=(-.15,2.2));axes(ax)
        ax.tick_params(labelsize=8.5);ax.text(.5,-.32,label,transform=ax.transAxes,ha='center',fontsize=9.5)
    top[0].set(ylim=(0,7.3),yticks=[0,2,4,6]);top[1].set(ylim=(0,46),yticks=[0,10,20,30,40]);top[2].set(yscale='log',ylim=(7e-5,.053))
    fig.legend(*top[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.003),ncol=4,borderpad=.3,handlelength=1.6,columnspacing=1.25)
    source=HERE/'figure_data/pca_packets_f0_s201.csv'
    import hashlib
    provenance=json.loads((HERE/'figure_data/pca_packets_provenance.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==provenance['exported_csv_sha256']
    coords=list(__import__('csv').DictReader(source.open(encoding='utf-8')))
    colors=['#0067A5','#C65D00','#16803D','#B5202D','#7548A3','#79543A','#B33783','#3E5865','#817100','#007F8B']
    markers=['o','s','^','D','v','P','X','<','>','h']
    for ax,arm,label in [(fig.add_subplot(grid[1,:3]),'P0','(d) Patch-Lite'),(fig.add_subplot(grid[1,3:]),'H0','(e) HStem')]:
        subset=[r for r in coords if (r['arm'],r['fold'],r['seed'])==(arm,'0','201')];assert len(subset)==2000
        for t,c,m in zip(range(31,41),colors,markers):
            r=[v for v in subset if int(v['tx_raw_id'])==t];ax.scatter([float(v['pc1']) for v in r],[float(v['pc2']) for v in r],c=[c],s=7,marker=m,alpha=.85,linewidths=0,rasterized=False,label=str(t))
        axes(ax,'PC1','PC2');ax.tick_params(labelsize=8.5)
        ax.text(.5,1.05,label+' · fold 0, seed 201',transform=ax.transAxes,ha='center',fontsize=9.5)
    handles=[Line2D([],[],marker=m,c=c,ls='',ms=4.5,label=str(t)) for t,c,m in zip(range(31,41),colors,markers)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.005),ncol=10,fontsize=8.5,handletextpad=.25,columnspacing=.65,borderpad=.35,title='TX ID (independent PCA bases)',title_fontsize=8.5)
    export(fig,'representation_geometry')

def main():
    apply_style();data,_=read_inputs()
    for fn in (receiver_performance,confusion,efficiency,paired_tokenizers,mechanism,geometry):fn(data)
    print('Six quantitative figures exported from frozen evidence.',flush=True)

if __name__=='__main__':main()
