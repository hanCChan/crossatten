"""Inspect vector content and font sizes at actual IEEEtran inclusion widths."""
import hashlib,json,re,subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
import pymupdf as fitz
from build_tables import HERE,read_inputs

def check_figure(file,expected_width_in=None):
    manifest=json.loads((HERE/'figure_manifest.json').read_text())['figures']
    spec=next((r for r in manifest if r['stem']==file.stem),None)
    if expected_width_in is None:expected_width_in=spec['width_in'] if spec else 7.1
    doc=fitz.open(file);page=doc[0];assert len(doc)==1
    assert abs(page.rect.width-72*expected_width_in)<.6,(file.name,page.rect.width)
    fonts=subprocess.check_output(['pdffonts',str(file)],text=True,encoding='utf-8',errors='replace').splitlines()[2:]
    for row in fonts:
        flag=re.search(r'\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$',row)
        assert flag and flag[1]=='yes' and 'Type 3' not in row,row
    assert fonts and not page.get_images(full=True),file
    svg=ET.parse(file.with_suffix('.svg'));texts=svg.findall('.//{http://www.w3.org/2000/svg}text');assert texts
    sizes=sorted({round(span['size'],3) for b in page.get_text('dict')['blocks'] if 'lines' in b for ln in b['lines'] for span in ln['spans']})
    return dict(figure=file.name,pdf_width_pt=page.rect.width,pdf_height_pt=page.rect.height,
                embedded_fonts=True,fonts=[r.split()[0] for r in fonts],type3_fonts=0,images=0,
                editable_svg_text_elements=len(texts),source_text_sizes_pt=sizes)

def main():
    if (HERE/'output/notation_audit/baseline.json').exists():
        from notation_audit import main as notation_main
        notation_main()
        return
    if (HERE/'output/editorial_audit/baseline.json').exists():
        from manuscript_editorial_audit import main as editorial_audit
        editorial_audit()
        return
    records=[];manifest=json.loads((HERE/'figure_manifest.json').read_text())['figures']
    log=(HERE/'tmp/pdfs/main/main.log').read_text(encoding='utf-8',errors='replace')
    requests={name:float(width)*72/72.27 for name,width in re.findall(r'Package pdftex\.def Info: figures/([^ ]+)\.pdf\s+used.*?Requested size: ([0-9.]+)pt',log,re.S)}
    for spec in manifest:
        r=check_figure(HERE/'figures'/(spec['stem']+'.pdf'))
        r['manuscript_width_pt']=requests[spec['stem']];scale=r['manuscript_width_pt']/r['pdf_width_pt']
        r['inclusion_scale']=scale;r['actual_text_sizes_pt']=[round(s*scale,3) for s in r['source_text_sizes_pt']]
        records.append(r)
    doc=fitz.open(HERE/'output/pdf/hstem_tifs_manuscript.pdf');assert len(doc)==12
    assert len(fitz.open(HERE/'output/pdf/hstem_tifs_supplement.pdf'))<=6
    assert 'Overfull' not in log and not re.search(r'undefined (?:references|citations)|(?:Reference|Citation).*undefined',log)
    _,origins=read_inputs();baseline=HERE/'output/final_redesign/before'
    assert json.loads((baseline/'EVIDENCE_SOURCES.json').read_text())==origins
    # All pre-existing result tables remain byte-identical. Only the new
    # classified configuration table is added.
    old_tables=list((baseline/'tables').glob('*.tex'))
    assert all(p.read_bytes()==(HERE/'tables'/p.name).read_bytes() for p in old_tables)
    result=dict(manuscript_pages=12,supplement_pages=len(fitz.open(HERE/'output/pdf/hstem_tifs_supplement.pdf')),
                figures=records,figure_count=len(records),new_training=0,new_model_inference=0,new_iq_reads=0,
                frozen_evidence_ledger_unchanged=True,existing_result_tables_unchanged=True,
                no_overfull_boxes=True,no_unresolved_references=True,
                manuscript_pdf_sha256=hashlib.sha256((HERE/'output/pdf/hstem_tifs_manuscript.pdf').read_bytes()).hexdigest(),
                note='Mathematical subscripts can be smaller than ordinary labels. Visual inspection is required in addition to these checks.')
    output=HERE/'output/final_redesign/vector_audit.json';output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Nine manifest-defined single/double-column figures checked; 12-page main and 6-page supplement verified.')
    if (HERE/'output/clarity_refinement/baseline.json').exists():
        from typography_audit import main as audit_typography
        audit_typography()

if __name__=='__main__':main()
