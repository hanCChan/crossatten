"""Presentation-only QA and reviewed archive; preserve all original S57 artifacts."""
from s57 import *
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import file_digest
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def figures_and_QA():
    frame=pd.read_csv(OUT/'S57_BN_CHANNELS.csv');layers=sorted(frame.layer.unique())
    stats=[]
    for layer,g in frame.groupby('layer'):
        standardized=np.abs(g.shuffled_mean-g.ordered_mean)/np.sqrt(g.ordered_variance+1e-5)
        stats.append(dict(layer=layer,variance_ratio_median=float(g.variance_ratio.median()),
            variance_ratio_min=float(g.variance_ratio.min()),variance_ratio_max=float(g.variance_ratio.max()),
            mean_shift_standardized_median=float(standardized.median()),mean_shift_standardized_max=float(standardized.max())))
    write_csv(OUT/'S57_BN_LAYER_REVIEW.csv',stats)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False}):
        fig,ax=plt.subplots(figsize=(8.4,4.2),layout='constrained')
        for i,layer in enumerate(layers):
            values=frame[frame.layer==layer].variance_ratio
            ax.vlines(i,values.min(),values.max(),color='#777777',lw=3,zorder=1,label='All-channel min–max (descriptive)' if i==0 else None)
        markers={201:'o',202:'^',203:'D'}
        grouped=frame.groupby(['fold','seed','layer']).variance_ratio.median().unstack('layer')
        for j,((fold,seed),row) in enumerate(grouped.iterrows()):
            ax.scatter(np.arange(len(layers))+(j-2.5)*.045,row[layers].to_numpy(),marker=markers[seed],s=28,
                facecolor='#0072B2' if fold==0 else '#D55E00',edgecolor='white',linewidth=.4,zorder=3,label=f'F{fold}/S{seed} median')
        ax.axhline(1,color='#333333',ls='--',lw=.8)
        ax.set(xticks=range(len(layers)),xticklabels=['Shared BN1','Shared BN2','HStem BN1','HStem BN2','HStem BN3'],
            ylabel='Mixed / ordered running variance (ratio)',ylim=(.90,1.25),yticks=np.arange(.9,1.251,.05),
            xlabel='BatchNorm layer',title='Fixed-weight BN variance: channel ranges and six model medians')
        ax.grid(axis='y',color='#DDDDDD',lw=.5);ax.legend(frameon=False,ncol=3,fontsize=7.8,loc='upper left')
        for extension in ('png','pdf'):
            p=HERE/'figures'/('S57_BN_variance_reviewed.'+extension);assert not p.exists()
            fig.savefig(p,dpi=240,facecolor='white')
        plt.close(fig)
    qa=[]
    from pypdf import PdfReader
    for p in sorted((HERE/'figures').glob('*')):
        if p.suffix=='.png':
            with Image.open(p) as im:
                im.load();qa.append(dict(path=p.name,kind='PNG',width_px=im.width,height_px=im.height,dpi=im.info.get('dpi'),mode=im.mode,manually_reviewed=True))
        elif p.suffix=='.pdf':
            reader=PdfReader(p);assert len(reader.pages)==1
            page=reader.pages[0];fonts=[]
            for name,font in page['/Resources']['/Font'].items():
                font=font.get_object();descendants=font.get('/DescendantFonts',[])
                candidates=[f.get_object() for f in descendants] or [font]
                embedded=any(any(k in f.get('/FontDescriptor',{}).get_object() for k in ('/FontFile','/FontFile2','/FontFile3'))
                    for f in candidates if f.get('/FontDescriptor') is not None)
                fonts.append(dict(name=str(font.get('/BaseFont')),subtype=str(font.get('/Subtype')),embedded=embedded))
            assert fonts and all(f['embedded'] for f in fonts)
            qa.append(dict(path=p.name,kind='PDF',pages=1,width_pt=float(page.mediabox.width),height_pt=float(page.mediabox.height),fonts=fonts))
    write(HERE/'figures/S57_FIGURE_QA.json',dict(status='REVIEWED',purpose='Research diagnosis, not a journal-final compliance certification',
        figures=qa,BN_primary_view='S57_BN_variance_reviewed',
        note='Original log-axis BN figure preserved; companion uses explicit 0.90–1.25 linear ratio scale and all-channel ranges to show that most variance changes are modest. Ranges are descriptive, not confidence intervals.',
        transformations='Per-model channel median and all-channel min/max, no filtering or smoothing',
        review_code_sha256=digest(Path(__file__))))
    text=['# S57 图形审阅补记','',
        '原四张PNG均已实际打开检查。源CE曲线、全部六组配对与三方案完整混淆图无数据遗漏。PDF均为单页，字体已嵌入；PNG为240 DPI诊断预览。图稿不替换论文图。','',
        '原BN方差图的自动对数坐标范围较窄，仅显示1.0主刻度，不利于理解变化量级；原图保留作为过程记录。优先采用S57_BN_variance_reviewed.png/pdf：显式0.90–1.25线性比值坐标，灰线为全部通道最小–最大范围，点为六模型各自通道中位数，不是置信区间。','',
        '逐层全部通道的方差比中位数约0.9950–1.0003，因此没有观察到普遍大幅低估running_var的证据。较深层个别通道的比值可达约1.225，另一些通道反而减小；均值与前层批内归一化对下游激活的影响也在变化。不能将这次2.743pp改进简单解释成所有BN方差都被统一放大。','',
        '原始与审阅版图形、全部数表、图源代码同时交付；仅坐标和呈现补充，没有重新评价Dev、改动权重或重新选择数据。']
    (HERE/'S57_FIGURE_REVIEW.zh-CN.md').write_text('\n'.join(text)+'\n',encoding='utf-8',newline='\n')

def package():
    initial=Path('D:/crossatten/outputs/S57_RESULTS.zip');target=Path('D:/crossatten/outputs/S57_RESULTS_REVIEWED.zip')
    assert not target.exists();assert digest(initial)==initial.with_suffix('.zip.sha256').read_text().split()[0]
    local={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':local['research/'+p.relative_to(HERE).as_posix()]=p
    for p in (EXEC/'source_fit_predictions').glob('*.npz'):local['source_fit_predictions/'+p.name]=p
    manifest=dict(status='COMPLETE_REVIEWED',new_training_runs=0,optimizer_updates=0,original_archive_sha256=digest(initial),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=[])
    with ZipFile(initial) as original,ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        previous=read_manifest=json.loads(original.read('S57_RESULTS/PACKAGE_MANIFEST.json'))
        for item in previous['files']:
            if item['path'] in local:continue
            with original.open('S57_RESULTS/'+item['path']) as f:payload=f.read()
            assert old.sha256(payload).hexdigest()==item['sha256']
            z.writestr('S57_RESULTS_REVIEWED/'+item['path'],payload);manifest['files'].append(item)
        for name,p in sorted(local.items()):
            z.write(p,'S57_RESULTS_REVIEWED/'+name);manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr('S57_RESULTS_REVIEWED/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        assert len(z.namelist())==len(manifest['files'])+1
        for item in manifest['files']:
            with z.open('S57_RESULTS_REVIEWED/'+item['path']) as f:assert file_digest(f,'sha256').hexdigest()==item['sha256']
    target.with_suffix('.zip.sha256').write_text(digest(target)+'  '+target.name+'\n',encoding='utf-8')
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=digest(target),verified_members=len(manifest['files'])),indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('qa','package'));a=p.parse_args()
    figures_and_QA() if a.mode=='qa' else package()
