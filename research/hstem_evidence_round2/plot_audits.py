"""Standalone audit figures. Never edits manuscript figures or frozen results."""
from pathlib import Path
import csv,hashlib,json,platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'figures'
BLUE='#0072B2';ORANGE='#D55E00';GRAY='#767676'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(fig,stem):
    for ext in ('pdf','svg','png'):
        fig.savefig(OUT/(stem+'.'+ext),dpi=240,facecolor='white',bbox_inches=None)
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'research/s45b_physics_protocol';eng=ROOT/'research/s46b_compute_matched_fr'
    synthetic=list(csv.DictReader((source/'SYNTHETIC_CASES.csv').open(encoding='utf-8')))
    real=list(csv.DictReader((source/'SOURCE_PHYSICS_QC.csv').open(encoding='utf-8')))
    summary=read(source/'S45B_SYNTHETIC_GATE.json');gate=read(eng/'S46B_ENGINEERING_GATE.json')
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.edgecolor':'#444444','axes.linewidth':.7,'grid.alpha':.2,'grid.linewidth':.6}):
        fig,axes=plt.subplots(2,2,figsize=(10.2,6.8),layout='constrained')
        selected=[r for r in synthetic if r['snr_db']=='noiseless' and float(r['true_timing_samples'])==0 and int(r['repeat'])==0]
        selected.sort(key=lambda r:float(r['true_cfo_hz']))
        truth=np.array([float(r['true_cfo_hz']) for r in selected])/1000
        lag=np.array([float(r['lag_cfo_hz']) for r in selected])/1000;joint=np.array([float(r['joint_cfo_hz']) for r in selected])/1000
        ax=axes[0,0];ax.plot([-4.2,4.2],[-4.2,4.2],color=GRAY,ls='--',lw=1,label='Truth reference')
        ax.scatter(truth,lag,s=36,marker='x',color=ORANGE,label='Chirp-lag phase only',zorder=3)
        ax.scatter(truth,joint,s=42,marker='o',facecolors='none',edgecolors=BLUE,label='Up/down + chirp lag',zorder=4)
        ax.set(xlim=(-4.3,4.3),ylim=(-4.3,4.3),xlabel='Known injected CFO (kHz)',ylabel='Estimated CFO (kHz)',title='(a) Resolving the integer CFO branch')
        ax.grid(True);ax.legend(fontsize=7.5,loc='upper left',frameon=False)
        ax=axes[0,1];levels=[-10,0,10,20,40,'noiseless'];values=[next(r for r in summary['summaries'] if r['snr_db']==v) for v in levels]
        accepted=np.array([r['accepted'] for r in values]);rejected=105-accepted
        ax.bar(np.arange(6),accepted,color=BLUE,width=.62,label='Pass fixed quality check')
        ax.bar(np.arange(6),rejected,bottom=accepted,color='white',edgecolor=GRAY,hatch='///',width=.62,label='Quality check rejected')
        ax.set(xticks=np.arange(6),xticklabels=['−10','0','10','20','40','No noise'],ylim=(0,132),xlabel='Injected SNR (dB)',ylabel='Engineering test cases',title='(b) Coverage of the fixed quality check')
        for i,r in enumerate(values):ax.text(i,108,str(r['accepted'])+'/105',ha='center',va='bottom',fontsize=7.5)
        ax.legend(fontsize=7.3,loc='upper center',ncol=2,frameon=False)
        tx=np.array([int(r['tx']) for r in real]);cfo=np.array([float(r['joint_cfo_hz']) for r in real])/1000
        ax=axes[1,0]
        for i,mark in enumerate(('o','s','^')):
            ids=np.arange(len(real))%3==i;ax.scatter(tx[ids],cfo[ids],s=22,marker=mark,facecolors='none',edgecolors=BLUE,linewidths=.8)
        ax.set(xticks=[1,5,10,15,20,25],xlabel='TX ID (RX1 source observations)',ylabel='Diagnostic total CFO (kHz)',title='(c) All 75 fixed source windows')
        ax.grid(True);ax.text(.98,.06,'3 windows per TX; no calibrated CFO truth',transform=ax.transAxes,ha='right',fontsize=7.5)
        ax=axes[1,1];energy=np.array([100*float(r['trueib_retained_energy']) for r in real])
        for i,mark in enumerate(('o','s','^')):
            ids=np.arange(len(real))%3==i;ax.scatter(tx[ids],energy[ids],s=22,marker=mark,facecolors='none',edgecolors=ORANGE,linewidths=.8)
        ax.set(xticks=[1,5,10,15,20,25],ylim=(98.3,99.3),xlabel='TX ID (same 75 source windows)',ylabel='TrueIB retained energy (%)',title='(d) Measured passband energy retention')
        ax.grid(True);ax.text(.98,.05,'Energy retention is not fingerprint retention',transform=ax.transAxes,ha='right',fontsize=7.5)
        fig.suptitle('S45-B: known-truth tests and source-only physical diagnostics',fontsize=12)
        save(fig,'S45B_physics_audit')
        fig,axes=plt.subplots(1,2,figsize=(10.2,3.5),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
        ax=axes[0]
        for y,color,ranges in [(1,BLUE,[[0,349]]),(0,ORANGE,[[0,169],[180,349]])]:
            ax.add_patch(Rectangle((0,y-.21),350,.42,facecolor='none',edgecolor=GRAY,linestyle='--',linewidth=.8))
            for lo,hi in ranges:ax.add_patch(Rectangle((lo,y-.21),hi-lo+1,.42,facecolor=color,alpha=.85))
        ax.annotate('10-position gap',xy=(175,0),xytext=(175,-.65),ha='center',fontsize=8,arrowprops={'arrowstyle':'->','lw':.7})
        ax.set(xlim=(-8,358),ylim=(-.9,1.6),yticks=[0,1],yticklabels=['CM-LP-FR','HStem'],xlabel='RF-view index relative to start of nominal footprint',title='(a) Actual gradient support through the shared CNN')
        ax.text(.02,.95,'Second token; frozen BN',transform=ax.transAxes,va='top',fontsize=8)
        ax=axes[1];ax.axis('off')
        data=[['Whole-model parameters','133,690','134,190'],['Tokenizer Conv MACs','42,467,328','42,467,328'],
              ['Nominal footprint span','350','350'],['Active gradient positions','350','340'],['Synthetic feature rank','64','64']]
        table=ax.table(cellText=data,colLabels=['Verified quantity','HStem','CM-LP-FR'],loc='center',cellLoc='center',colWidths=[.51,.235,.255])
        table.auto_set_font_size(False);table.set_fontsize(8.3);table.scale(1,1.8)
        for (row,col),cell in table.get_celld().items():
            cell.set_linewidth(.4);cell.set_edgecolor('#cccccc')
            if row==0:cell.set_facecolor('#edf3f7');cell.set_text_props(weight='bold')
            elif col==0:cell.set_text_props(ha='left')
        ax.set_title('(b) Budget and representation checks')
        ax.text(.5,.02,'Initialized/synthetic measurements; formal fits = 0',transform=ax.transAxes,ha='center',fontsize=8)
        fig.suptitle('S46-B: CM-LP-FR adds a compute-budget control; dense Long-Patch is retained',fontsize=11.3)
        save(fig,'S46B_support_audit')
    manifest=dict(client_date='2026-12-01',destination='Standalone research audit, not manuscript figures',
        source_files={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'SYNTHETIC_CASES.csv',source/'SOURCE_PHYSICS_QC.csv',source/'S45B_SYNTHETIC_GATE.json',eng/'S46B_ENGINEERING_GATE.json']},
        dimensions_inches=dict(physics=[10.2,6.8],support=[10.2,3.5]),png_dpi=240,matplotlib=matplotlib.__version__,numpy=np.__version__,python=platform.python_version(),
        uncertainty='None: engineering test cases and conditional source observations; no population confidence interval',
        glyphs='PDF TrueType embedded; SVG text remains editable',missing_data='Quality rejections retained explicitly',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'FIGURE_PROVENANCE.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    (OUT/'CAPTIONS_AND_ALT_TEXT.md').write_text('''# Audit figures

S45B_physics_audit: Four panels show the phase-only CFO ambiguity versus the joint known-truth estimate, fixed quality-check pass/reject counts at each SNR, the 75 RX1 source total-CFO diagnostics, and their TrueIB energy retention. Every source window and rejected engineering case is retained. Three source windows per TX are repeated observations within one acquisition, not independent receivers or sessions. No classifier accuracy is displayed. The CSV and JSON files in the provenance manifest provide the data alternative.

S46B_support_audit: Gradient support measured at token index 1 on the shared CNN input view grid spans 350 positions for both models, but CM-LP-FR activates only 340 because a ten-position middle gap remains. The table records exact parameter/MAC accounting and ranks of features from identical synthetic inputs. This is not an end-to-end raw-IQ locality claim, trained-feature result, or capacity-equivalence proof. All values are supported by S46B_ENGINEERING_GATE.json.
''',encoding='utf-8',newline='\n')
    print('Two standalone audit figures exported as PDF/SVG/PNG with data provenance; no manuscript figures touched.',flush=True)

if __name__=='__main__':main()
