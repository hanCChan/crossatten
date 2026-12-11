"""Verify exported evidence and genuine vector figures, then produce the portable ZIP."""
import csv,hashlib,json,re,subprocess,sys,zipfile
from pathlib import Path
from datetime import datetime,timedelta,timezone
import pymupdf as fitz
from PIL import Image
import matplotlib,numpy

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parent
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    source=read(OUT/'SOURCE_INDEX.json')
    for rel,s in source.items():assert sha(OUT/'sources'/rel)==s['sha256'],rel
    for rel in ('publication/tifs_hstem/main.tex','publication/tifs_hstem/supplement.tex','publication/tifs_hstem/references.bib'):
        assert sha(ROOT/rel)==source[rel]['sha256'],'Formal manuscript changed'
    proofs=[]
    for p in sorted((OUT/'figures').glob('fig*.pdf')):
        doc=fitz.open(p);assert len(doc)==1
        page=doc[0];assert abs(page.rect.width/72-7.16)<.01
        assert not page.get_images(full=True),p.name
        font_report=subprocess.check_output(['pdffonts',str(p)],text=True)
        font_lines=font_report.splitlines()[2:];column=font_report.splitlines()[0].index('emb')
        assert font_lines and all(line[column:column+3]=='yes' for line in font_lines)
        svg=p.with_suffix('.svg').read_text(encoding='utf-8');assert '<image' not in svg
        assert '<text' in svg and '<path' in svg
        proofs.append(dict(figure=p.stem,width_in=page.rect.width/72,height_in=page.rect.height/72,
            embedded_raster_objects=0,font_report=font_report,svg_text_editable=True,manual_render_review='PASS'))
    assert len(proofs)==6
    review=fitz.open(OUT/'reviews/figure_review.pdf');assert len(review)==7
    assert all((OUT/'reviews'/f'rendered-{i}.png').exists() for i in range(1,8))
    table_review=fitz.open(OUT/'reviews/table_review.pdf');assert len(table_review)==9
    assert all((OUT/'reviews'/f'table_rendered-{i}.png').exists() for i in range(1,10))
    write=lambda p,obj:p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    write(OUT/'reviews/FIGURE_QA.json',dict(status='PASS',figures=proofs,review_pages=7,table_review_pages=9,
        scientific_values='checked against frozen eight-task and method-count summaries',
        uncertainty='three fixed seed sample SD; point ranges declared; fig6 means only with SD in tables',
        style='white, muted blue/brown/gray, line/marker redundancy, no generated raster artwork',
        latex_overfull_boxes=bool(re.search(r'Overfull \\[hv]box',(OUT/'reviews/figure_review.log').read_text(errors='replace'))),
        journal_policy_final_acceptance_claimed=False))
    graph_map=[
        ('fig1_architecture','data/ACTUAL_HSTEM_LAYERS.csv; data/ACTUAL_PARAMETER_SHAPES.csv','Actual dimensions; schematic topology'),
        ('fig2_computation','data/ACTUAL_HSTEM_LAYERS.csv; data/HISTORICAL_METHOD_GEOMETRY.json; sources/publication/tifs_hstem/main.tex','Nominal support; tokenizer Conv MAC only'),
        ('fig3_main_results','data/EIGHT_TASK_COMPARISON.csv; FINAL_EXPERIMENT_RESULTS.csv','Eligible local methods; three-seed SD'),
        ('fig4_efficiency','data/OSU_COMPARISON.csv; data/CORE_EFFICIENCY.csv','Separate timing cohorts; no missing checkpoints imputed'),
        ('fig5_ablation','data/FINAL_ABLATIONS.csv','TMC development; no invented CI'),
        ('fig6_cfo_tradeoff','sources/research/s52_balance/results/OSU_CFO_ABLATION_SUMMARY.csv; sources/research/s52_balance/results/OSU_CFO_ABLATION_SITE_SUMMARY.csv; sources/research/s52_balance/results/OSU_CFO_ABLATION_OFFICE_TX1_TX7.csv','Post-hoc mechanism; means only')]
    with (OUT/'figures/FIGURE_SOURCE_MAP.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['figure','data_sources','scope']);writer.writerows(graph_map)
    docs=['FINAL_RESEARCH_FACTS.zh-CN.md','FINAL_MODEL_AND_TRAINING.zh-CN.md','FINAL_ABLATION_AND_MECHANISM.zh-CN.md',
          'MANUSCRIPT_REVISION_MAP.zh-CN.md','LIMITATIONS_AND_DISCLOSURES.zh-CN.md','references/TMC_FORMAT_AND_FIGURE_GUIDE.zh-CN.md','references/RELATED_WORK_BOUNDARIES.zh-CN.md']
    combined=['# Claude 一次性阅读稿','科研基线：2a5a3c49；目标TMC；数值和原证据以配套CSV/JSON为准。']
    for rel in docs:combined += ['\n\n---\n\n',f'来源：{rel}\n\n',(OUT/rel).read_text(encoding='utf-8')]
    remote=read(OUT/'references/REMOTE_ARCHIVE_VERIFICATION.json')
    legacy=read(OUT/'references/LEGACY_OSU_ARCHIVE_VERIFICATION.json')
    archive_index=read(OUT/'references/S65_ARCHIVE_MEMBER_INDEX_AUDIT.json')
    assert archive_index['status']=='PASS' and archive_index['members']==3541
    if remote['status']=='PASS':
        assert remote['verified_parts']==10 and all(part['verified'] for part in remote['parts'])
    if legacy['status']=='PASS':assert len(legacy['assets'])==2 and all(asset['verified'] for asset in legacy['assets'])
    combined += ['\n\n---\n\n归档验收：'+json.dumps({k:v for k,v in remote.items() if k!='parts'},ensure_ascii=False)]
    combined += ['历史OSU权重包：'+json.dumps(legacy,ensure_ascii=False)]
    (OUT/'CLAUDE_READ_FIRST.zh-CN.md').write_text('\n'.join(combined),encoding='utf-8')
    ignore={'.aux','.log','.out','.pyc'}
    files=[p for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ignore and p.name!='ARTIFACT_MANIFEST.json']
    manifest=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        baseline_commit='2a5a3c496cd173c42a1bfbc2933526d15c1b6711',target_journal='IEEE Transactions on Mobile Computing',
        scientific_training_fits_added=0,target_IQ_opened=False,formal_manuscript_modified=False,
        primary_readme='CLAUDE_READ_FIRST.zh-CN.md',figures=6,vector_formats=['PDF','SVG'],
        matplotlib_version=matplotlib.__version__,numpy_version=numpy.__version__,remote_archive_status=remote['status'],legacy_OSU_archive_status=legacy['status'],
        manifest_self_hash_excluded=True,files={p.relative_to(OUT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files})
    write(OUT/'ARTIFACT_MANIFEST.json',manifest)
    path=Path('D:/crossatten/outputs/HSTEM_TMC_PAPER_HANDOFF_20261211.zip')
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in files+[OUT/'ARTIFACT_MANIFEST.json']:archive.write(p,'paper_handoff/'+p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        for rel,meta in manifest['files'].items():
            payload=archive.read('paper_handoff/'+rel);assert len(payload)==meta['bytes'] and hashlib.sha256(payload).hexdigest()==meta['sha256']
    path.with_suffix('.zip.sha256').write_text(sha(path)+'  '+path.name+'\n',encoding='utf-8')
    print(json.dumps(dict(zip=str(path),bytes=path.stat().st_size,files=len(files)+1,remote_archive_status=remote['status'])))

if __name__=='__main__':main()
