"""Audit real figure text spans in the final, compiled IEEEtran manuscript."""
from collections import Counter
import hashlib,json,re,subprocess
from statistics import median
import pymupdf as fitz
from build_tables import HERE

OUT=HERE/'output/clarity_refinement'

def spans(page):
    return [s for b in page.get_text('dict')['blocks'] if 'lines' in b
            for line in b['lines'] for s in line['spans'] if s['text'].strip()]

def placement(page,source,scale):
    """Recover the translation from matching embedded glyph origins.

    Font sizes below are read from the compiled manuscript, not predicted by
    this transform. Only the source rectangle's location uses the transform.
    Multiple unique labels must agree on the same placement.
    """
    candidates=[]
    for old in spans(source):
        if len(old['text'])<4:continue
        for new in spans(page):
            if old['text']==new['text'] and old['font']==new['font'] and abs(new['size']-old['size']*scale)<.06:
                candidates.append((new['origin'][0]-old['origin'][0]*scale,
                                   new['origin'][1]-old['origin'][1]*scale))
    assert candidates,'No matching embedded figure glyphs found'
    key,count=Counter((round(x,1),round(y,1)) for x,y in candidates).most_common(1)[0]
    assert count>=3,(key,count)
    matches=[(x,y) for x,y in candidates if (round(x,1),round(y,1))==key]
    x,y=median(v[0] for v in matches),median(v[1] for v in matches)
    return fitz.Rect(x,y,x+source.rect.width*scale,y+source.rect.height*scale),count

AXES={'Accuracy (%)','Full-model parameters','Batch-128 throughput (packets/s)',
      'RX-equal accuracy (%)','HStem − Long-Patch (pp)','Accuracy change (pp)',
      'True TX','Predicted TX','Row-normalized predictions (%)','PC1','PC2','Δ acc. (pp)'}
MODULES={'Fixed RF views','Shared CNN','HStem','Conv1D','BN','GELU',
         'Linear + position + LN','2 × (4-head MHA + Add + LN)',
         'Final LN → mean → Linear','32 × 64 tokens','Pointwise channel mixing',
         '1   Conv1D → BN → GELU','2   Conv1D → BN → GELU','3   Conv1D → BN → GELU','4   Affine Conv1D',
         'Grouped Conv1D · 8 groups'}

def classify(span,number):
    value=span['text'].strip()
    if span['size']<8 and (span['flags']&1 or 'STIX' in span['font']):
        return 'mathematical subscript/superscript',None
    if value in AXES:return 'axis title',9.5
    if re.match(r'^\([a-e]\)',value):return 'panel title',9.0 if number==5 else 9.5
    if number in (1,2,3) and value in MODULES:return 'architecture module',9.5
    if number in (1,2,3) and re.fullmatch(r'[\d,]+\s*×\s*\d+',value):return 'tensor dimensions',9.0
    if number==5 and re.fullmatch(r'\d+\.\d',value):return 'confusion cell',8.0
    return 'ordinary text',8.0

def main():
    OUT.mkdir(exist_ok=True)
    doc=fitz.open(HERE/'output/pdf/hstem_tifs_manuscript.pdf')
    assert len(doc)==12
    assert all(abs(p.rect.width-612)<.01 and abs(p.rect.height-792)<.01 for p in doc)
    log=(HERE/'tmp/pdfs/main/main.log').read_text(encoding='utf-8',errors='replace')
    requests={name:float(width)*72/72.27 for name,width in re.findall(
        r'Package pdftex\.def Info: figures/([^ ]+)\.pdf\s+used.*?Requested size: ([0-9.]+)pt',log,re.S)}
    pages={}
    for page in doc:
        for b in page.get_text('blocks'):
            match=re.match(r'^Fig\.\s+(\d+)\.',b[4].strip())
            if match:pages[int(match[1])]=page.number
    records=[];violations=[]
    for spec in json.loads((HERE/'figure_manifest.json').read_text())['figures']:
        number=spec['number'];stem=spec['stem'];page=doc[pages[number]]
        with fitz.open(HERE/'figures'/(stem+'.pdf')) as source:
            scale=requests[stem]/source[0].rect.width
            region,support=placement(page,source[0],scale)
            selected=[]
            for s in spans(page):
                box=fitz.Rect(s['bbox']);center=(box.tl+box.br)/2
                if not region.contains(center):continue
                role,target=classify(s,number)
                item=dict(text=s['text'],font=s['font'],size_pt=round(s['size'],4),
                          color_rgb=f'#{s["color"]:06x}',bbox_pt=list(s['bbox']),origin_pt=list(s['origin']),
                          flags=s['flags'],role=role,minimum_target_pt=target,
                          meets_target=target is None or s['size']>=target-.06)
                selected.append(item)
                if not item['meets_target']:violations.append(dict(figure=number,**item))
            ordinary=[s for s in selected if s['minimum_target_pt'] is not None]
            assert len(ordinary)>10
            records.append(dict(number=number,stem=stem,page=page.number+1,region_bbox_pt=list(region),
                 placement_matching_spans=support,inclusion_scale=scale,
                 ordinary_minimum_actual_pt=min(s['size_pt'] for s in ordinary),
                 ordinary_maximum_actual_pt=max(s['size_pt'] for s in ordinary),spans=selected))
    checks=OUT/'pdf_checks';checks.mkdir(exist_ok=True)
    outputs={}
    for command in ('pdffonts','pdfimages','pdfinfo'):
        args=[command]+(['-list'] if command=='pdfimages' else [])+[str(HERE/'output/pdf/hstem_tifs_manuscript.pdf')]
        result=subprocess.run(args,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        outputs[command]=result.stdout.decode('utf-8',errors='replace')
        # Preserve the tool's exact output, including Windows line endings.
        (checks/(command+'.txt')).write_bytes(result.stdout)
    for row in outputs['pdffonts'].splitlines()[2:]:
        flag=re.search(r'\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$',row)
        assert flag and flag[1]=='yes' and 'Type 3' not in row,row
    assert all(not p.get_images(full=True) for p in doc)
    assert not re.search(r'^\s*\d+\s+\d+\s',outputs['pdfimages'],re.M)
    baseline=json.loads((OUT/'baseline.json').read_text())
    unchanged={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()==digest
               for p,digest in baseline['frozen_data_sha256'].items()}
    assert all(unchanged.values())
    assert (HERE/'main.tex').read_bytes()==(OUT/'before/main.tex').read_bytes()
    assert (HERE/'supplement.tex').read_bytes()==(OUT/'before/supplement.tex').read_bytes()
    assert all(p.read_bytes()==(HERE/'tables'/p.name).read_bytes() for p in (OUT/'before/tables').glob('*.tex'))
    result=dict(method='Actual PyMuPDF spans from final compiled main PDF; source-to-manuscript glyph matches locate figure regions only',
        manuscript_sha256=hashlib.sha256((HERE/'output/pdf/hstem_tifs_manuscript.pdf').read_bytes()).hexdigest(),
        manuscript_pages=len(doc),page_size_pt=[612,792],fonts_all_embedded=True,type3_fonts=0,raster_images=0,
        figures=records,violations=violations,all_ordinary_spans_at_least_8_pt=not violations,
        frozen_data_files_byte_identical=unchanged,main_and_supplement_tex_byte_identical=True,
        all_result_tables_byte_identical=True,new_training=0,new_inference=0,new_iq_reads=0,
        tolerance_pt=.06,math_note='Small mathematical scripts are reported separately; outlined math glyphs are vector paths, not text spans.')
    (HERE/'FIGURE_TYPOGRAPHY_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print([(r['number'],r['ordinary_minimum_actual_pt']) for r in records])
    assert not violations,[(r['figure'],r['text'],r['size_pt'],r['minimum_target_pt']) for r in violations]
    print('Actual manuscript typography, fonts, vector content, 12 pages and unchanged frozen data verified.')

if __name__=='__main__':main()
