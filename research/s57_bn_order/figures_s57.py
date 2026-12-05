"""Transparent research-review figures, separate from approved manuscript figures."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
FIG=HERE/'figures'

def main():
    FIG.mkdir(exist_ok=True);manifest=[]
    styles=dict(fontsize=9,font='DejaVu Sans')
    with plt.rc_context({'font.family':styles['font'],'font.size':9,'axes.titlesize':10,
                         'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'}):
        def export(fig,name,sources,description):
            records=[]
            for suffix in ('png','pdf'):
                p=FIG/(name+'.'+suffix);assert not p.exists(),'Keep previously reviewed figures'
                fig.savefig(p,dpi=240,facecolor='white')
                records.append(dict(path=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            manifest.append(dict(name=name,description=description,source_tables=sources,transformations='No filtering or smoothing; all fixed models retained',
                intended_medium='Research diagnostic report, provisional general format, manuscript unchanged',
                width_in=float(fig.get_figwidth()),height_in=float(fig.get_figheight()),exports=records))
            plt.close(fig)
        history=pd.read_csv(OUT/'S57_ORIGINAL_HISTORY.csv');source=pd.read_csv(OUT/'S57_SOURCE_METRICS.csv')
        fig,axes=plt.subplots(2,3,figsize=(10.8,5.9),layout='constrained',sharex=True,sharey=True)
        for ax,((fold,seed),g) in zip(axes.flat,history.groupby(['fold','seed'])):
            ax.plot(g.epoch,g.raw_source_rx_equal_ce,color='#0072B2',lw=1.5,label='Student (original)')
            ax.plot(g.epoch,g.source_rx_equal_ce,color='#D55E00',ls='--',lw=1.5,label='EMA + ordered BN')
            value=source[(source.fold==fold)&(source.seed==seed)&(source.variant=='B_shuffle')].source_RX_equal_CE.iloc[0]
            ax.scatter([40],[value],marker='D',s=32,facecolor='#009E73',edgecolor='black',linewidth=.4,zorder=5,label='Mixed BN: epoch 40 only')
            ax.set(title=f'Fold {fold}, seed {seed}',xlim=(1,42),ylim=(0,max(history.source_rx_equal_ce.max(),history.raw_source_rx_equal_ce.max())*1.05))
            ax.grid(axis='y',color='#DDDDDD',lw=.5)
        axes[0,0].legend(frameon=False,fontsize=7.3,loc='upper right')
        fig.supxlabel('Original training epoch');fig.supylabel('Clean source-validation RX-equal cross entropy')
        export(fig,'S57_source_curves',['S57_ORIGINAL_HISTORY.csv','S57_SOURCE_METRICS.csv'],
            'Six full 40-epoch source curves; mixed calibration is a single endpoint, not a retrained curve. No uncertainty intervals.')

        summary=pd.read_csv(OUT/'S57_FIT_METRICS.csv')
        pivot=summary.pivot(index=['fold','seed'],columns='variant',values='accuracy_pct')
        fig,ax=plt.subplots(figsize=(6.4,4.2),layout='constrained')
        order=['A_original','B_ordered','B_shuffle']
        for (fold,seed),r in pivot.iterrows():
            ax.plot(range(3),r[order].to_numpy(),marker='o' if fold==0 else 's',ms=5,
                color='#0072B2' if fold==0 else '#D55E00',lw=.9,alpha=.8,label=f'F{fold}/S{seed}')
        ax.set(xticks=range(3),xticklabels=['Original A','Ordered BN\noriginal S56 B','Fixed mixed BN\nzero updates'],
            ylabel='Dev RX-equal accuracy (%)',ylim=(0,100),title='All six paired models; unchanged EMA parameters in the BN comparison')
        ax.grid(axis='y',color='#DDDDDD',lw=.5);ax.legend(frameon=False,ncol=2,fontsize=8,loc='lower left')
        export(fig,'S57_paired_accuracy',['S57_FIT_METRICS.csv'],'All six paired Dev observations; fixed training repeats, no independent-RX or seed-population interval shown.')

        bn=pd.read_csv(OUT/'S57_BN_CHANNELS.csv');grouped=bn.groupby(['fold','seed','layer']).variance_ratio.median().unstack('layer')
        layers=grouped.columns.tolist();fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        for (fold,seed),row in grouped.iterrows():
            ax.plot(range(len(layers)),row.to_numpy(),marker='o' if fold==0 else 's',ms=4,
                color='#0072B2' if fold==0 else '#D55E00',lw=.8,alpha=.8,label=f'F{fold}/S{seed}')
        ax.axhline(1,color='#555555',ls='--',lw=.8);ax.set_yscale('log',base=2)
        ax.set(xticks=range(len(layers)),xticklabels=[x.replace('net.embedder.cnn_stem.','') for x in layers],
            ylabel='Mixed / ordered running variance\n(per-model channel median; log2 axis)',xlabel='BatchNorm layer',
            title='Fixed-parameter change in stored BN variance')
        ax.legend(frameon=False,ncol=3,fontsize=8);ax.grid(axis='y',color='#DDDDDD',lw=.5)
        export(fig,'S57_BN_variance',['S57_BN_CHANNELS.csv'],
            'Each point is one model median over its layer channels; channels are not independent models. Reference line is a ratio of one.')

        c=json.loads((OUT/'S57_CONFUSIONS.json').read_text());fig,axes=plt.subplots(1,3,figsize=(12.5,4.1),layout='constrained')
        titles=['Original A','S56 B: ordered BN','Same B parameters: mixed BN']
        for ax,key,title in zip(axes,order,titles):
            raw=np.asarray(c['pooled'][key]);percent=100*raw/raw.sum(1,keepdims=True)
            im=ax.imshow(percent,cmap='Blues',vmin=0,vmax=100,interpolation='nearest')
            for i in range(10):
                for j in range(10):
                    ax.text(j,i,f'{percent[i,j]:.1f}',ha='center',va='center',fontsize=6.2,color='white' if percent[i,j]>55 else '#222222')
            ax.set(title=title,xticks=range(10),yticks=range(10),xticklabels=range(31,41),yticklabels=range(31,41),xlabel='Predicted TX')
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel('True TX');fig.colorbar(im,ax=list(axes),fraction=.025,pad=.02,label='Row-normalized recall (%)')
        export(fig,'S57_TX_confusions',['S57_CONFUSIONS.json'],
            'Pooled 60000 decisions per variant, 6000 per TX; repeated fixed-model decisions are correlated. Shared 0–100% color scale; all cells annotated.')
    (FIG/'FIGURE_MANIFEST.json').write_text(json.dumps(dict(matplotlib=matplotlib.__version__,figures=manifest),indent=2)+'\n',encoding='utf-8')
    print('S57 four diagnostic figures exported as PNG/PDF',flush=True)

if __name__=='__main__':main()
