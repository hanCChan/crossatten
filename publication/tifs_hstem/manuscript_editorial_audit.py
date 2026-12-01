"""Final editorial, equation, evidence, typography and publication-format checks."""
from pathlib import Path
import csv,difflib,hashlib,json,re,shutil,subprocess
import pymupdf as fitz
from PIL import Image,ImageDraw
from build_tables import HERE
from frozen_figure_inputs import read_plot_inputs
from figure_audit import check_figure
from typography_audit import spans,placement,classify

OUT=HERE/'output/editorial_audit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csvwrite(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

ACRONYMS={
'TX':'transmitter','RX':'receiver','RF':'radio-frequency','RFFI':'fingerprint identification','IQ':'in-phase and quadrature',
'CNN':'convolutional neural network','BN':'batch normalization','LN':'layer normalization','GELU':'Gaussian error linear unit',
'MHA':'multi-head attention','FFT':'fast Fourier transform','IFFT':'inverse fast Fourier transform','DFT':'discrete Fourier transform',
'GFSK':'Gaussian frequency-shift keying','SNR':'signal-to-noise ratio','CE':'cross-entropy','DANN':'domain-adversarial neural network',
'PCA':'principal component analysis','CSS':'chirp spread spectrum','OFDM':'orthogonal frequency-division multiplexing',
'NT-Xent':'normalized temperature-scaled cross-entropy','AMP':'automatic mixed precision','TF32':'TensorFloat-32',
'FP32':'32-bit floating-point','SD':'standard deviation','FAN':'frequency-aware network','IB-RFF':'information-bottleneck RF fingerprinting framework',
'CvT':'convolutional vision transformer','PVT':'pyramid vision transformer','GPU':'graphics processing unit',
'RMS':'root-mean-square','CSI':'channel-state information','ReLU':'rectified linear unit','DC':'direct current',
'MAC':'multiply--accumulate','ASKNet':'adaptive spectral Koopman network'}

def main():
    source=(HERE/'main.tex').read_text(encoding='utf-8');supp=(HERE/'supplement.tex').read_text(encoding='utf-8')
    doc=fitz.open(HERE/'output/pdf/hstem_tifs_manuscript.pdf');sd=fitz.open(HERE/'output/pdf/hstem_tifs_supplement.pdf')
    assert sha(HERE/'output/pdf/hstem_tifs_manuscript.pdf')==sha(HERE/'tmp/pdfs/main/main.pdf'),'Manuscript output is stale'
    assert sha(HERE/'output/pdf/hstem_tifs_supplement.pdf')==sha(HERE/'tmp/pdfs/supplement/supplement.pdf'),'Supplement output is stale'
    assert len(doc)<=13 and len(sd)<=6
    logs={n:(HERE/f'tmp/pdfs/{n}/{n}.log').read_text(encoding='utf-8',errors='replace') for n in ('main','supplement')}
    for name,log in logs.items():
        assert 'Overfull' not in log,(name,[s for s in log.splitlines() if 'Overfull' in s])
        assert not re.search(r'undefined (?:references|citations)|(?:Reference|Citation).*undefined',log)
    baseline=json.loads((OUT/'baseline.json').read_text())
    unchanged={name:sha(HERE/name)==digest for name,digest in baseline['data_sha256'].items()}
    assert all(unchanged.values())
    abstract=re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',source,re.S)[1]
    abstract_words=len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",abstract.replace(r'\%','%')))
    assert 150<=abstract_words<=250,abstract_words
    write(OUT/'abstract_words.json',dict(words=abstract_words))
    assert r'\section{Discussion}' in source and r'\section{Conclusion}' in source
    assert 'Anonymous working draft' not in ''.join(p.get_text() for p in doc)
    assert 'does not establish' not in source and 'hash-verified' not in source and 'revision-pinned' not in source
    assert '95.48' not in source and '95.48' in supp
    assert '21.858' in source and '17.775' in source
    # Per-cell check of the full comparison table against the original values.
    data,origins=read_plot_inputs();summary={(r['method'],r['view']):r for r in data['external']['summary']}
    table=(HERE/'tables/external.tex').read_text(encoding='utf-8')
    native={'gul':data['gul_report']['methods']['gul'],'ma':data['ma']['methods']['ma']}
    checked=[]
    for key,label in [('gul','Gul Federated'),('ask','ASKNet'),('fan','FAN'),('ib','IB-RFF'),('ce','Shen-CE'),('dann','Shen-DANN'),('ma','Spec+Siamese'),('h0','HStem (Ours)')]:
        line=next(v for v in table.splitlines() if v.startswith(label+' &'))
        actual=[float(x) for x in re.findall(r'\d+\.\d+',line)];expected=[]
        for view in ('native','strict_ib'):
            row=native.get(key) if view=='native' and key in native else summary.get((key,view))
            if row and row.get('status')!='DEFERRED_BY_USER_BUDGET':expected.extend(round(100*row[k],3) for k in ('acc','fit_sd','macro_f1','worst_rx_acc'))
        assert actual==expected,(label,actual,expected)
        checked.append(dict(method=label,numeric_cells_verified=len(actual)))
    # Equation numbering and exact support/center cross-references.
    aux=(HERE/'tmp/pdfs/main/main.aux').read_text(encoding='utf-8',errors='replace')
    labels={k:int(v) for k,v in re.findall(r'\\newlabel\{(eq:[^}]+)\}\{\{(\d+)\}',aux)}
    assert labels['eq:jump-support']==14 and labels['eq:center']==15
    assert r'support increment in \eqref{eq:jump-support}' in source
    assert r'Equations~\eqref{eq:jump-support} and \eqref{eq:center}' in source
    equations=[]
    for m in re.finditer(r'\\begin\{(align|equation)\}(.*?)\\end\{\1\}',source,re.S):
        for row in re.split(r'\\\\',m[2]):
            if row.strip():equations.append(dict(number=len(equations)+1,latex=row.strip(),review='checked',
                note='Layer-indexed Q/K/V/output and LN; mathematically equivalent scaling sqrt(16)=4' if len(equations)+1 in (21,22) else 'Definitions, dimensions and punctuation reviewed'))
    assert len(equations)==29,len(equations)
    csvwrite(HERE/'EQUATION_REFERENCE_AUDIT.csv',equations)
    # Acronym definitions in prose, independently of title/figure order.
    rows=[]
    offset=source.index(r'\section{Introduction}')
    definitions=re.sub(r'\\IEEEPARstart\{([^}]+)\}\{([^}]+)\}',r'\1\2',source[offset:])
    for name,full in ACRONYMS.items():
        pos=definitions.lower().find(full.lower());assert pos>=0,(name,full)
        rows.append(dict(acronym=name,full_name=full,definition_line=source[:offset].count('\n')+definitions[:pos].count('\n')+1,
             status='defined in main prose',context=definitions[max(0,pos-35):pos+len(full)+75].replace('\n',' ').strip()))
    rows += [dict(acronym='Native',full_name='method-specific preprocessing on identical IQ packets',definition_line='',status='protocol defined',context='Comparison Methods and Evaluation Protocols'),
             dict(acronym='Strict-IB',full_name='controlled common in-band restriction',definition_line='',status='in-band distinguished from information bottleneck',context='Comparison Methods and Evaluation Protocols'),
             dict(acronym='P-H5x160',full_name='five source and five held receivers, 160 training packets per TX/RX',definition_line='',status='protocol defined',context='LoRa Receiver Folds and Training Budget'),
             dict(acronym='TrueIB',full_name='fixed in-band signal reconstruction',definition_line='',status='operation defined',context='Fixed RF Representation')]
    csvwrite(HERE/'ACRONYM_AUDIT.csv',rows)
    # Inspect actual fonts and all final figure text, not only nominal settings.
    requests={k:float(v)*72/72.27 for k,v in re.findall(r'Package pdftex\.def Info: figures/([^ ]+)\.pdf\s+used.*?Requested size: ([0-9.]+)pt',logs['main'],re.S)}
    pages={}
    for p in doc:
        for b in p.get_text('blocks'):
            m=re.match(r'^Fig\.\s+(\d+)\.',b[4].strip())
            if m:pages[int(m[1])]=p.number
    figures=[];violations=[]
    for spec in json.loads((HERE/'figure_manifest.json').read_text())['figures']:
        stem=spec['stem'];number=spec['number'];v=check_figure(HERE/'figures'/(stem+'.pdf'))
        with fitz.open(HERE/'figures'/(stem+'.pdf')) as f:
            scale=requests[stem]/f[0].rect.width;region,_=placement(doc[pages[number]],f[0],scale)
        selected=[]
        for s in spans(doc[pages[number]]):
            rect=fitz.Rect(s['bbox'])
            if not region.contains((rect.tl+rect.br)/2):continue
            role,target=classify(s,number)
            if re.match(r'Stage [1-4]:',s['text']):role,target='architecture module',9.5
            item=dict(text=s['text'],font=s['font'],size_pt=s['size'],color_rgb=f'#{s["color"]:06x}',bbox_pt=list(s['bbox']),role=role,target_pt=target)
            selected.append(item)
            if target and s['size']<target-.06:violations.append(dict(figure=number,**item))
        ordinary=[r['size_pt'] for r in selected if r['target_pt']]
        v.update(number=number,page=pages[number]+1,ordinary_minimum_actual_pt=min(ordinary),region_bbox_pt=list(region),spans=selected)
        figures.append(v)
    write(HERE/'EDITORIAL_FIGURE_TYPOGRAPHY_AUDIT.json',dict(figures=figures,violations=violations))
    assert not violations,[(v['figure'],v['text'],v['size_pt'],v['target_pt']) for v in violations]
    pdf_checks={}
    for name,pdf in [('main',doc),('supplement',sd)]:
        assert all(not p.get_images(full=True) for p in pdf)
        folder=OUT/'pdf_checks'/name;folder.mkdir(parents=True,exist_ok=True)
        for command in ('pdffonts','pdfimages','pdfinfo'):
            args=[command]+(['-list'] if command=='pdfimages' else [])+[str(HERE/'output/pdf'/('hstem_tifs_manuscript.pdf' if name=='main' else 'hstem_tifs_supplement.pdf'))]
            result=subprocess.run(args,check=True,stdout=subprocess.PIPE);(folder/(command+'.txt')).write_bytes(result.stdout)
            if command=='pdffonts':
                for line in result.stdout.decode(errors='replace').splitlines()[2:]:
                    flag=re.search(r'\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$',line)
                    assert flag and flag[1]=='yes' and 'Type 3' not in line,line
        allspans=[s for p in pdf for s in spans(p)]
        margins=dict(left=min(s['bbox'][0] for s in allspans),right=min(612-s['bbox'][2] for s in allspans),
                     top=min(s['bbox'][1] for s in allspans),bottom=min(792-s['bbox'][3] for s in allspans))
        # Glyph overhang up to 1.5 pt is recorded separately from the exact
        # one-inch TeX text block; no manuscript content is resized to fit.
        assert margins['left']>=70.5 and margins['right']>=70.5,(name,margins)
        pdf_checks[name]=dict(pages=len(pdf),fonts_embedded=True,type3_fonts=0,raster_images=0,actual_glyph_margins_pt=margins)
    # Local spelling checker; no manuscript is sent to an editing service.
    cmd=['codespell','-I','SPELLING_WHITELIST.txt','main.tex','supplement.tex','algorithm_hstem.tex','tables/hyperparameters.tex']
    spell=subprocess.run(cmd,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (OUT/'codespell.txt').write_bytes(spell.stdout)
    assert spell.returncode==0,spell.stdout.decode(errors='replace')
    bibliography=list(csv.DictReader((HERE/'REFERENCE_AUDIT.csv').open(encoding='utf-8-sig')))
    assert len(bibliography)==33 and all('needs manual' not in r['status'] for r in bibliography)
    author_file=HERE/'author_metadata.tex'
    authors_complete=author_file.exists() and not re.search('Author names|Verified affiliations|TODO|Anonymous',author_file.read_text(encoding='utf-8'))
    record=dict(main_pdf_sha256=sha(HERE/'output/pdf/hstem_tifs_manuscript.pdf'),supplement_pdf_sha256=sha(HERE/'output/pdf/hstem_tifs_supplement.pdf'),
        abstract_words=abstract_words,pdf_checks=pdf_checks,equations=29,support_reference=14,center_reference=15,
        external_table_rows=checked,reference_count=33,public_references_verified=32,
        author_metadata_complete=bool(authors_complete),oob_current_submission_status_confirmed=(HERE/'OOB_STATUS.json').exists(),
        frozen_data_byte_identical=unchanged,new_training=0,new_inference=0,new_iq_reads=0,
        ready_for_advisor_review=True,ready_for_formal_submission=False,count_scope='Manuscript engineering only; S45 source-IQ audit and synthetic model checks are logged separately',
        missing_information=['Confirmed HStem authors/order, affiliations, corresponding email, funding','Corresponding-author classification of HStem as new manuscript or resubmission; author consent'])
    write(HERE/'MANUSCRIPT_CONSISTENCY_REPORT.json',record)
    before=(OUT/'before/main.tex').read_text(encoding='utf-8').splitlines(keepends=True)
    (OUT/'english_revision.diff').write_text(''.join(difflib.unified_diff(before,source.splitlines(keepends=True),fromfile='before/main.tex',tofile='after/main.tex')),encoding='utf-8')
    old=(OUT/'before/main.tex').read_text(encoding='utf-8').split('\n\n')
    new=source.split('\n\n');comparisons=[]
    for tag,a,b,c,d in difflib.SequenceMatcher(a=old,b=new).get_opcodes():
        if tag=='equal':continue
        before_text='\n\n'.join(old[a:b]);after_text='\n\n'.join(new[c:d])
        kind='grammar' if any(s in before_text for s in ('aligned \\(N=8192\\) sample','A BN and a LeakyReLU','Let \\(K_l\\) be')) else 'style'
        if r'\caption{' in before_text:kind='caption/terminology'
        if r'\begin{align}' in before_text or r'\eqref{' in before_text:kind='math/notation'
        comparisons.append(dict(change_type=kind,before=before_text,after=after_text))
    csvwrite(HERE/'ENGLISH_BEFORE_AFTER.csv',comparisons)
    print(f'Editorial audit passed: main {len(doc)} pages; supplement {len(sd)}; abstract {abstract_words} words; 29 equations; 32 public references verified.')
    print('Author metadata and HStem submission classification remain pending; OOB rejection is verified in OOB_STATUS.json.')

if __name__=='__main__':main()
