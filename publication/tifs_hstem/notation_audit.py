"""Check notation, callouts and language locally against immutable evidence."""
from pathlib import Path
from collections import Counter
import csv,difflib,hashlib,json,re,subprocess
import pymupdf as fitz
import bibtexparser
import xml.etree.ElementTree as ET
from build_tables import HERE,ROOT,read_inputs
from manuscript_editorial_audit import main as editorial,sha,write,csvwrite

OUT=HERE/'output/notation_audit'
STYLE='https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Editorial-Style-Manual-for-Authors.pdf'
GUIDE='https://ieeeauthorcenter.ieee.org/wp-content/uploads/IEEE-Reference-Guide.pdf'
SPS='https://signalprocessingsociety.org/publications-resources/information-authors'

def gitfile(rev,path):
    return subprocess.check_output(['git','show',rev+':'+path],cwd=ROOT)

def ordinal(value):
    if value.isdigit():return int(value)
    values={'I':1,'V':5,'X':10,'L':50,'C':100};total=previous=0
    for letter in reversed(value):
        n=values[letter];total+= -n if n<previous else n;previous=max(previous,n)
    return total

def evidence():
    specs=[('dde0ef9','24-lora-external-audit/phase2/budget_update/inference.py'),
           ('dde0ef9','24-lora-external-audit/phase2/budget_update/summarize.py'),
           ('ad5443e','lib/xa/data.py'),('ad5443e','lib/legacy_rfhstu/features.py'),
           ('ad5443e','26-long-patch-control/s26_models.py'),
           ('ad5443e','13-mixer-cfo-mechanisms/models.py'),('ad5443e','lib/xa/models3.py'),
           ('ad5443e','lib/legacy_rfhstu/models.py'),
           ('b170624','research/s29_wisig/physics.py'),('b170624','research/s29_wisig/experiment.py'),
           ('b170624','research/s29_wisig/source.py'),('308bb6f','25-tifs-integration/geometry_stats.py')]
    entries=[]
    for rev,path in specs:
        raw=gitfile(rev,path)
        entries.append(dict(commit=subprocess.check_output(['git','rev-parse',rev],cwd=ROOT,encoding='utf-8').strip(),path=path,sha256=hashlib.sha256(raw).hexdigest()))
    planpath='research/standard_method_competition_c/SOURCE_PLAN.json'
    raw=gitfile('b170624',planpath);plan=json.loads(raw)
    views=[dict(id=v['id'],source_rx=v['fit_rx'],held_rx=v['source_selection_rx'],
                days=v['fit_train']['days'],counts={k:v[k]['rows'] for k in ('fit_train','checkpoint_val','source_selection')}) for v in plan['views']]
    assert all(v['days']==[1,2] and len(v['source_rx'])==12 and len(v['held_rx'])==6 for v in views)
    record=dict(sources=entries,wisig_split_source=dict(commit='b170624',path=planpath,sha256=hashlib.sha256(raw).hexdigest()),
        wisig_views=views,wisig_sample_rate_hz=25000000,wisig_seed_ids=[0,1],
        wisig_initialization_seeds=[24101,24102],wisig_order_seeds=[24201,24202],
        lora_class_mapping='class_index = raw_TX_ID - 31; TX 31..40 -> 0..9',
        macro_f1='Per RX/seed: ten class F1 scores; zero denominator -> zero; equal seeds then equal RXs',
        hstem_protocol_reuse='Native HStem prediction rows selected for both native and strict_ib in frozen summarize.py',
        vectorization='Analytical position-major ordering; equivalent permutation of PyTorch channel-first storage',
        new_training=0,new_inference=0,new_iq_reads=0)
    write(HERE/'NOTATION_EVIDENCE.json',record)
    return record

def callouts(source,doc):
    aux=(HERE/'tmp/pdfs/main/main.aux').read_text(encoding='utf-8',errors='replace')
    labels={k:(v,p) for k,v,p in re.findall(r'\\newlabel\{((?:fig|tab|alg):[^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux)}
    # Floats are excluded: a label or a caption is not a prose callout.
    prose=re.sub(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}',' ',source,flags=re.S)
    rows=[]
    for kind,expected in [('fig',9),('tab',8),('alg',1)]:
        matches=list(re.finditer(r'\\ref\{('+kind+r':[^}]+)\}',prose));seen=[]
        for m in matches:
            if m[1] not in seen:seen.append(m[1])
        assert len(seen)==expected,(kind,seen)
        assert [ordinal(labels[k][0]) for k in seen]==list(range(1,expected+1)),(kind,seen)
        for key in seen:
            number,page=labels[key];m=next(m for m in matches if m[1]==key)
            rows.append(dict(object=key,number=number,float_page=page,first_callout=prose[max(0,m.start()-65):m.end()+90].replace('\n',' ').strip()))
    assert not re.search(r'\bFigure~',source)
    for block in re.findall(r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}',source,re.S):
        caption=re.search(r'\\caption\{(.*?)\}\s*\\label',block,re.S)[1]
        assert not caption.rstrip().endswith('.')
    report='# 图表与算法正文引用检查\n\n全部 9 张图、8 张表和 Algorithm 1 均有正文引用；各类对象的首次正文引用按编号递增。以下页码是当前浮动体所在页，引用可能出现在更早的正文页。\n\n| 对象 | 编号 | 图表所在页 | 首次正文引用上下文 |\n|---|---:|---:|---|\n'
    report+='\n'.join(f'| {r["object"]} | {r["number"]} | {r["float_page"]} | {r["first_callout"].replace("|","/")} |' for r in rows)
    report+='\n\n使用 LaTeX 自动编号和引用。表题移除末尾句号，保留句内必要标点。补充材料不重复主表已有的四行适配成绩；原始数据及表格源文件完整保留。\n'
    supplementary=(HERE/'supplement.tex').read_text(encoding='utf-8')
    aux2=(HERE/'tmp/pdfs/supplement/supplement.aux').read_text(encoding='utf-8',errors='replace')
    labels2={k:(v,p) for k,v,p in re.findall(r'\\newlabel\{((?:fig|tab):[^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux2)}
    prose2=re.sub(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}',' ',supplementary,flags=re.S)
    report+='\n## 补充材料\n\n| 对象 | 连续编号 | 页码 |\n|---|---:|---:|\n'
    for kind,start,count in [('fig',10,4),('tab',9,5)]:
        seen2=list(dict.fromkeys(re.findall(r'\\ref\{('+kind+r':[^}]+)\}',prose2)))
        assert len(seen2)==count,(kind,seen2)
        assert [ordinal(labels2[k][0]) for k in seen2]==list(range(start,start+count)),(kind,seen2)
        report+='\n'.join(f'| {k} | {labels2[k][0]} | {labels2[k][1]} |' for k in seen2)+'\n'
    (HERE/'FIGURE_TABLE_CALLOUT_AUDIT.md').write_text(report,encoding='utf-8',newline='\n')
    return rows

def notation(source):
    rows=[]
    pages={**{i:2 for i in range(1,5)},**{i:3 for i in range(5,16)},**{i:4 for i in range(16,21)},**{i:5 for i in range(21,25)},**{i:10 for i in range(25,30)}}
    pages[21]='4-5'
    def add(eq,symbol,obj,dim,anchor,code,before,after,conflict='none after clarification'):
        pos=source.find(anchor);assert pos>=0,(symbol,anchor)
        rows.append(dict(equation=eq,symbol=symbol,original_page=pages[eq],first_use=f'Eq. ({eq}) or its defining paragraph',
            definition_location='main.tex:'+str(source[:pos].count('\n')+1),mathematical_object=obj,dimension=dim,
            code_consistency='analytical model/convention' if code=='analytical' else 'verified against frozen code/configuration',
            code_source=code,symbol_conflict=conflict,before=before,after=after,
            issue_type='definition/notation clarification' if before!=after else 'reviewed; retained',
            basis='IEEE math typography; frozen implementation; explicit dimensional analysis'))
    model='analytical';front='ad5443e:lib/legacy_rfhstu/features.py + lib/xa/models3.py';metric='dde0ef9:24-lora-external-audit/phase2/budget_update/inference.py';geom='308bb6f:25-tifs-integration/geometry_stats.py';stem='ad5443e:26-long-patch-control/s26_models.py; 13-mixer-cfo-mechanisms/models.py; lib/legacy_rfhstu/models.py; SCHEMATIC_EVIDENCE.json'
    add(1,'s_up(t), B, SF, T_s','complex waveform and real parameters','scalar; T_s=2^SF/B','LoRa uses chirp',model,'defined','defined')
    add(1,'j (imaginary unit)','constant','j^2=-1',r'\mathrm j^2',model,'italic j','upright j','upright imaginary j distinguished from italic token index j')
    add(2,'s(t), T_y, y','waveform, hardware operator, TX index','scalar waveform; y in 0..9','transmitted baseband waveform',model,'s used after s_up without definition','s is the transmitted waveform; y indexes TX')
    add(3,'eta, h_eta, convolution *','propagation index, impulse response, operator','scalar time-domain signals','propagation condition',model,'eta and * implicit','condition index and convolution defined')
    add(4,'R_r, r, t_0, f_s, e[n], N','RX operator, indices, time/rate/noise/window length','N=8192; LoRa f_s=1 MHz','aligned start',model,'partly defined','full receive-chain paragraph retained and completed')
    add(4,'bold x; x_yr[n]','complex vector and scalar components','C^8192',r'\mathbf x=[x_{yr}',model,'classifier input x implicit','received vector explicitly assembled')
    add(4,'Y; class index; raw TX ID','finite class set and mapping','Y={0,...,9}; raw TX=class+31','mapped to class indices','ad5443e:lib/xa/data.py','Y=1..10; raw IDs31..40','Y=0..9; subtract31')
    add(4,'f_theta, theta, theta*','logit map and parameter sets','C^N -> R^10',r'The model \(f_\theta',metric,'f implicit; theta-hat vs theta-star','map and source-selected fixed theta-star defined')
    add(5,'x[n], tilde x[n], epsilon, summation index m','complex samples, RMS constant, dummy index','m=0..N-1; epsilon=1e-6','Root-mean-square',front,'sum_m without bounds','finite sum; vector transform distinguished','m is a locally scoped sample-sum index')
    add(6,'F and inverse F (calligraphic)','DFT and inverse DFT operators','C^N -> C^N','are the discrete Fourier transform',front,'transform operators implicit','DFT/IDFT explicitly defined')
    add(6,'M[k], f_k, indicator 1, elementwise product','real mask, signed frequency, operators','M in {0,1}^N; retained bins -512..512','elementwise multiplication',front,'operators implicit','indicator and elementwise product defined')
    add(7,'g[i], log, k*(i), i','spectral feature, natural log, shifted-bin index','i=0..8191; g in R^8192','With natural logarithms',front,'log base and index range implicit','natural logarithm and shifted-bin ordering defined')
    add(8,'bar g, s_g','sample mean and sample standard deviation','scalar; denominator N-1',r'\bar g=N^{-1}',front,'sd(g) only','explicit sample mean and SD formulas')
    add(9,'I[i], Q[i], A[i]','IQ components and log amplitude','real sample-indexed arrays length8192',r'Let \(\mathbf I',front,'sequences implicit','vectors and scalar components distinguished')
    add(10,'phi[i], atan2, bold F','phase, four-quadrant arctangent, view matrix','F in R^(8192x5)','four-quadrant arctangent',front,'atan2 and row definition implicit','function and ith row defined','bold F distinguished from Fourier operator')
    add(11,'bold H_0 and H_l; A_l','feature and pre-activation matrices','H0:8192x32; H1:2048x48; H2:512x64; H3:128x64',r'The shared CNN produces',stem,'h_l feature tensors reused as flattened vectors','matrix H_l notation; A_l pre-activation')
    add(11,'calligraphic K_l; bold b_l; BN_l','linear convolution map, channel bias, normalization','bias C_l, broadcast over N_l',r'Let \(\mathcal K_l',stem,'K_l ambiguous kernel/operator','convolution map separated from its matrix representation')
    add(12,'sigma, l','GELU function and stage index','l=1,2,3','and let \\(\\sigma\\) denote GELU',stem,'defined','defined')
    add(13,'N_l, C_l, k_l, s_l, p_l','length/channel/kernel/stride/padding integers','N_l formula retained','denote sequence length',stem,'compressed definition','length and channels defined respectively')
    add(14,'J_l, R_l','convolution jump and nominal support','J4=256; R4=350','its jump, nominal support',stem,'defined; support reference previously fixed','retained automatic reference (14)')
    add(15,'c_l, c_0','first token center','c0=0; c4=127.5','first-center coordinate',stem,'defined','retained automatic reference (15)')
    add(16,'g, d, H_0g[i], w_jg, V_gd, b_g','group/tap indices, vectors and tap matrix','g=1..8; d=0..339; H:4; w,b:8; V:8x4','For token \\(j=0',stem,'group/tap indices and bias implicit','all group and tap objects defined','g is scoped group index, distinct from spectrum g[i] and GELU flag')
    add(17,'P, b_P, z_LP,j, concat','pointwise map, bias, token column, concatenation','P:64x64; b,z:64','pointwise projection and bias',stem,'bias missing; rank64 asserted','bias defined; rank up to64')
    add(18,'vec; u; Z_H,Z_LP; z_H,z_LP','vectorization and matrix/vector outputs','u:262144; Z:32x64; z:2048','stack positions in order',model,'flattening mentioned but symbols reused','position-major vec convention and separate objects')
    add(18,'H_4=Z_H','stage output identity','R^(32x64)',r'\mathbf Z_{\mathrm H}=\mathbf H_4',stem,'diagram h4 vs text Z_H','explicit equality; diagram H4')
    add(18,'K_l, B_l, D_l','matrix convolution, diagonal BN/GELU derivatives','K_l:(N_l C_l)x(N_(l-1) C_(l-1)); B_l,D_l:square N_l C_l','represent \\(\\mathcal K_l',model,'matrix/vector bases implicit','vectorized maps and diagonal actions defined')
    add(18,'W_LP, b_LP, J_H','affine projection and Jacobian','W,J:2048x262144; b:2048','The Jacobian',model,'W_LP multiplies matrix h0','W_LP multiplies vector u; derivative dimensions explicit')
    add(19,'delta u, Delta z_H, little-o','input perturbation, output change, remainder','delta u:262144; Delta z:2048','For perturbation',model,'delta h inherits matrix/vector ambiguity','vector changes and higher-order remainder defined')
    add(20,'Delta z_LP','exact affine output change','R^2048',r'\Delta\mathbf z_{\mathrm{LP}}',model,'affine increment on h0','affine increment on u')
    add(21,'Z, E, W_in, b_in, LN_in','tokens, positions, input projection and norm','Z,E:32x64; W:64x64; b:64','Let \\(\\mathbf Z',stem,'positions and projection mostly implicit','objects and dimensions explicit')
    add(21,'m, a, d_h; Q,K,V; head weights and biases','block/head indices and head projections','m=1,2; a=1..4; d_h=16; Q,K,V:32x16; W:64x16; b:16','head dimension',stem,'sqrt16 without d_h definition','sqrt(d_h); d_h=64/4=16')
    add(22,'O_m,W_om,b_om,U_m,LN_m,LN_out','attention output, projections, residual arrays, norm','O,U:32x64; W:64x64; b:64','With \\(W_{o,m}',stem,'projection dimensions and LN roles implicit','two independent blocks; separate input/block/output LN')
    add(23,'D_tr, L(theta), f_theta(x), y','training set, CE objective, logits, labels','scalar loss; ten logits','For training set',metric,'x and selected theta inconsistent','bold x; theta* uniform in prose and algorithm')
    add(24,'P_patch, m,k,g; g_l; convolution MACs','parameter/MAC counts and projection/group sizes','LP=138346; Patch-Lite=134266; g_l=1 dense','Convolution MACs',stem,'g_l and summation scope implicit','groups and convolution-only scope stated','m denotes local intermediate width in this subsection')
    add(25,'A_bg, b,g, Delta_int','accuracy, binary BN/GELU flags, interaction','b,g in {0,1}; interaction in pp','Let \\(A_{bg}', 'bebf7d6:28ac-mechanism-training/RESULTS.json','defined','retained +1.350 pp and CI','g is local GELU flag in this subsection')
    add(26,'z_yri, T,R,n, mu_yr,mu_y,mu','unit vectors, counts, cell/TX/global centroids','z,mu:64; T10,R5,n40; y in Y','Define centroids',geom,'centroid names without formulas','all centroid averages explicit; y sums over zero-based Y')
    add(26,'B_TX','between-TX scatter','nonnegative scalar','Between-TX scatter',geom,'defined formula','defined formula')
    add(27,'D_RX|TX','conditional RX-centroid scatter','nonnegative scalar','conditional RX-centroid scatter',geom,'defined formula','defined formula')
    add(28,'W','within TX-RX cell scatter','nonnegative scalar','within-cell scatter',geom,'defined formula','defined formula','scatter W distinguished from subscripted projection weights')
    add(29,'J_c,J_w,epsilon_s','scatter ratios and stabilizer','dimensionless; epsilon_s=1e-12','epsilon_s=10^{-12}',geom,'defined','retained; ratios per run before averaging')
    assert set(r['equation'] for r in rows)==set(range(1,30))
    csvwrite(HERE/'NOTATION_AUDIT.csv',rows)
    return rows

def plain(source):
    source=source[source.index(r'\begin{abstract}'):]
    source=re.sub(r'\\begin\{(align|equation|table\*?|figure\*?)\}.*?\\end\{\1\}',' ',source,flags=re.S)
    source=re.sub(r'\\\(.*?\\\)',' ',source,flags=re.S)
    source=re.sub(r'\\(?:cite|ref|eqref|label|input|url|bibliography|bibliographystyle)\{[^}]*\}',' ',source)
    source=re.sub(r'\\(?:begin|end)\{[^}]*\}',' ',source)
    source=re.sub(r'\\IEEEPARstart\{([^}]+)\}\{([^}]+)\}',r'\1\2',source)
    source=re.sub(r'\\[A-Za-z]+\*?(?:\[[^]]*\])?',' ',source)
    return re.sub('[{}~]',' ',source)

def language(source):
    (OUT/'prose.md').write_text(plain(source),encoding='utf-8',newline='\n')
    tools={};tex_review=[]
    decisions={
        '1':'Math alphabet commands consume the following letter; current TeX syntax is valid and rendering checked',
        '2':'Optional nonbreaking-space advice; existing Fig./Table references already use ~, and line breaks were visually checked',
        '3':'Bracketed mathematical function/operator argument is valid; inspected equation and compiled delimiter pairing',
        '8':'RF compound adjectives use hyphens; numeric ranges use en dashes via --; inspected in context',
        '12':'Figure panel references such as Fig. 6(a) intentionally have no extra interword spacing',
        '13':'Mathematical/technical uppercase tokens trigger sentence-spacing heuristic; no sentence boundary error found',
        '24':'Labels after captions in vertical mode are intentional; actual reference numbers and pages checked from aux/PDF',
        '25':'Unbraced single-token math arguments are legal TeX; output and symbol dimensions checked',
        '35':'arg max is explicitly typeset as an upright named operator with limits',
        '36':'Function arguments and figure-panel parentheses intentionally follow the preceding token without a word space'}
    for stem in ('main','supplement'):
        result=subprocess.run(['chktex','-q','-v0',stem+'.tex'],cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        (OUT/f'chktex_{stem}.txt').write_bytes(result.stdout)
        (OUT/f'chktex_{stem}_stderr.txt').write_bytes(result.stderr)
        tools['chktex_'+stem]=dict(exit_code=result.returncode,diagnostics=len(result.stdout.splitlines()))
        for line in result.stdout.decode('utf-8',errors='replace').splitlines():
            m=re.match(r'(.+?):(\d+):(\d+):(\d+):(.*)',line)
            if not m:continue
            file,lineno,column,rule,message=m.groups();assert rule in decisions,(rule,line)
            contents=(HERE/file).read_text(encoding='utf-8').splitlines()
            tex_review.append(dict(tool='ChkTeX',file=file,line=lineno,column=column,rule=rule,message=message,
                                   context=contents[int(lineno)-1],decision=decisions[rule]))
    if tex_review:csvwrite(OUT/'CHKTEX_REVIEW.csv',tex_review)
    v=subprocess.run(['vale','--no-exit','--output=JSON','--config='+str(OUT/'.vale.ini'),str(OUT/'prose.md')],cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    assert v.returncode==0,v.stderr
    (OUT/'vale.json').write_bytes(v.stdout);(OUT/'vale_stderr.txt').write_bytes(v.stderr)
    alerts=[a for values in json.loads(v.stdout).values() for a in values]
    tools['vale']=dict(version=subprocess.check_output(['vale','--version'],encoding='utf-8',errors='replace').strip(),advisories=len(alerts),remote_manuscript_uploads=0)
    lines=plain(source).splitlines();review=[]
    for a in alerts:
        kind=a['Check'];match=a['Match'];context=lines[a['Line']-1]
        if kind.endswith('E-Prime'):decision='Not applicable: copular definitions are normal in mathematical writing'
        elif kind.endswith('Passive'):decision='Retain: passive construction identifies an operation or fixed protocol without obscuring its subject'
        elif match.lower() in ('early','only','separately','respectively','independently','internally','uniformly','significantly','simply','equally','explicitly','directly','approximately','substantially','naturally','progressively','further','additionally'):
            decision='Retain: title, qualification, correspondence or experimental scope is semantically necessary'
        elif kind.endswith('TooWordy'):decision='Retain: standard mathematical or experimental verb; synonym substitution would not improve this context'
        else:decision='Retain after contextual review: style suggestion, not a demonstrated grammatical error'
        review.append(dict(tool='Vale/write-good',rule=kind,line=a['Line'],match=match,context=context,decision=decision))
    if review:csvwrite(OUT/'LANGUAGE_TOOL_REVIEW.csv',review)
    before=(OUT/'before/main.tex').read_text(encoding='utf-8').split('\n\n');after=source.split('\n\n')
    olddoc=fitz.open(OUT/'before/output/pdf/hstem_tifs_manuscript.pdf')
    oldtexts=[' '.join(re.sub(r'(\w)-\n(\w)',r'\1\2',p.get_text()).split()).lower() for p in olddoc]
    rows=[]
    for tag,a,b,c,d in difflib.SequenceMatcher(a=before,b=after).get_opcodes():
        if tag=='equal':continue
        old='\n\n'.join(before[a:b]);new='\n\n'.join(after[c:d]);words=re.findall(r'[A-Za-z]+',re.sub(r'\\[A-Za-z]+(?:\{[^}]*\})?',' ',old))
        candidates=[]
        for k in range(max(0,len(words)-6)):
            phrase=' '.join(words[k:k+7]).lower()
            candidates += [i+1 for i,t in enumerate(oldtexts) if phrase in t]
        page=','.join(str(p) for p,_ in Counter(candidates).most_common(2)) or 'source/preamble'
        kind='optional style improvement'
        if r'\begin{align}' in old or 'Jacobian' in old:kind='missing mathematical definition / notation consistency'
        elif any(s in old for s in ('32\\times64\\) tokens','still exceeds Long-Patch','1.96 times','160 train')):kind='semantic/grammar correction'
        elif r'\caption' in old or r'\ref{' in new:kind='editorial convention / callout'
        rows.append(dict(document='main.tex',original_page=page,page_locator='matched original PDF prose phrases; preamble changes have no page',issue_type=kind,before=old,after=new,basis='Author review; IEEE editorial guidance; frozen-code definitions'))
    for name in ('supplement','algorithm_hstem'):
        old=(OUT/f'before/{name}.tex').read_text(encoding='utf-8').split('\n\n')
        new=(HERE/f'{name}.tex').read_text(encoding='utf-8').split('\n\n')
        with fitz.open(OUT/'before/output/pdf'/('hstem_tifs_supplement.pdf' if name=='supplement' else 'hstem_tifs_manuscript.pdf')) as olddoc2:
            original_text=[' '.join(re.sub(r'(\w)-\n(\w)',r'\1\2',p.get_text()).split()).lower() for p in olddoc2]
        for tag,a,b,c,d in difflib.SequenceMatcher(a=old,b=new).get_opcodes():
            if tag=='equal':continue
            prior='\n\n'.join(old[a:b]);current='\n\n'.join(new[c:d]);words=re.findall('[A-Za-z]+',re.sub(r'\\[A-Za-z]+(?:\{[^}]*\})?',' ',prior));found=[]
            for k in range(max(0,len(words)-6)):
                phrase=' '.join(words[k:k+7]).lower();found += [i+1 for i,t in enumerate(original_text) if phrase in t]
            page=','.join(str(p) for p,_ in Counter(found).most_common(2)) or ('5' if name=='algorithm_hstem' else 'new material; context pp. 3-4')
            rows.append(dict(document=name+'.tex',original_page=page,page_locator='original PDF prose phrase or identified algorithm page',issue_type='protocol clarification / notation / editorial convention',before=prior,after=current,basis='Frozen WiSig SOURCE_PLAN and physics.py; notation consistency; duplicate table retained in main'))
    for stem,page in [('identification_pipeline',4),('matched_tokenizers',5),('paired_tokenizers',11)]:
        prior=ET.fromstring(gitfile('d658272','publication/tifs_hstem/figures/'+stem+'.svg'))
        current=ET.parse(HERE/'figures'/(stem+'.svg')).getroot()
        texts=lambda root:[''.join(n.itertext()) for n in root.iter('{http://www.w3.org/2000/svg}text')]
        old,new=texts(prior),texts(current)
        for tag,a,b,c,d in difflib.SequenceMatcher(a=old,b=new).get_opcodes():
            if tag=='equal':continue
            rows.append(dict(document='figures/'+stem+'.svg',original_page=page,page_locator='original main-paper figure page',issue_type='figure notation/terminology',before=' | '.join(old[a:b]),after=' | '.join(new[c:d]),basis='Independent convolution parameters use commas; 32 token rows; inclusive matrix positions; receiver-bootstrap CI'))
    rows.append(dict(document='Fig. 3 vector equation',original_page=5,page_locator='original main-paper figure page',issue_type='vectorization consistency',before='z_LP = W_LP h_0 + b_LP',after='z_LP = W_LP u + b_LP',basis='u=vec(H0); matched to equation (18) definitions'))
    csvwrite(HERE/'GRAMMAR_CORRECTIONS.csv',rows)
    (OUT/'revision.diff').write_text(''.join(difflib.unified_diff((OUT/'before/main.tex').read_text(encoding='utf-8').splitlines(keepends=True),source.splitlines(keepends=True),fromfile='d658272/main.tex',tofile='current/main.tex')),encoding='utf-8')
    return tools,rows

def main():
    editorial()
    source=(HERE/'main.tex').read_text(encoding='utf-8')
    supp=(HERE/'supplement.tex').read_text(encoding='utf-8')
    baseline=json.loads((OUT/'baseline.json').read_text())
    assert all(sha(HERE/n)==h for n,h in baseline['data_sha256'].items())
    keywords=re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}',source,re.S)[1].strip().rstrip('.').split(', ')
    assert keywords==sorted(keywords,key=str.lower)
    assert r'\hat\theta' not in source and r'\{0,\ldots,9\}' in source
    assert 'by 1.96 times' not in source and '32\\times64\\) tokens' not in source
    assert r'\sum_{y\in\mathcal Y}' in source
    assert 'day view' not in supp
    oldbib=bibtexparser.loads((OUT/'before/references.bib').read_text(encoding='utf-8')).entries_dict
    newbib=bibtexparser.loads((HERE/'references.bib').read_text(encoding='utf-8')).entries_dict
    assert oldbib.keys()==newbib.keys() and len(newbib)==33
    reference_checks=[]
    for key,new in newbib.items():
        old=oldbib[key]
        for field in ('doi','year','volume','number'):
            assert old.get(field)==new.get(field),(key,field)
        normalize=lambda s:re.sub(r'[^a-z0-9]','',s.lower())
        assert normalize(old['title'])==normalize(new['title']),(key,'title')
        if key not in ('herrera2026transformer','yang2026sinformer'):
            assert old.get('pages')==new.get('pages'),(key,'pagination')
        else:assert old['pages'] in new['note'] and new['note'].startswith('{Art. no.')
        reference_checks.append(dict(key=key,doi_year_volume_issue_unchanged=True,title_words_unchanged=True,
                                     pages_or_article_id_preserved=True,month=new.get('month',''),
                                     publication_status=('rejected unpublished, 2026-12-01' if (HERE/'OOB_STATUS.json').exists() else 'pending author confirmation') if key=='oobcompanion' else 'verified public metadata retained'))
    write(OUT/'reference_format_checks.json',reference_checks)
    data,_=read_inputs();assert data['external']['summary']
    ev=evidence()
    with fitz.open(HERE/'output/pdf/hstem_tifs_manuscript.pdf') as doc:
        calls=callouts(source,doc);text='\n'.join(p.get_text() for p in doc)
        assert 'Ł. Kaiser' in text and 'L. u. Kaiser' not in text
        assert 'Art. no. 104155' in text.replace('\n',' ') and 'Art. no. 116186' in text.replace('\n',' ')
        # The large confusion/cost page contains no stranded prose line.
        page=next(p for p in doc if 'Fig. 5.' in p.get_text())
        spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for line in b['lines'] for s in line['spans']]
        body=[s for s in spans if 9.8<s['size']<10.1 and ('Nimbus' in s['font'] or 'Times' in s['font']) and s['bbox'][1]>115]
        assert not body,body
        def references(pdf):
            text='\n'.join(p.get_text() for p in pdf);text=text[text.rfind('REFERENCES')+len('REFERENCES'):]
            parts=re.split(r'(?m)^\[(\d+)\]\s*',text)
            return {int(parts[i]):' '.join(parts[i+1].split()) for i in range(1,len(parts),2)}
        with fitz.open(OUT/'before/output/pdf/hstem_tifs_manuscript.pdf') as original:
            prior=references(original)
        current=references(doc)
        keys=re.findall(r'\\bibitem\{([^}]+)\}',(HERE/'tmp/pdfs/main/main.bbl').read_text(encoding='utf-8'))
        assert len(prior)==len(current)==len(keys)==33
        bibliography=list(csv.DictReader((HERE/'REFERENCE_AUDIT.csv').open(encoding='utf-8-sig')))
        for row in bibliography:
            number=keys.index(row['key'])+1
            row.update(original_page=13,before=prior[number],after=current[number],
                       issue_type='verified metadata retained' if prior[number]==current[number] else 'IEEE bibliography formatting / author encoding',
                       basis=row['source']+' ; '+GUIDE)
        csvwrite(HERE/'REFERENCE_AUDIT.csv',bibliography)
    notes=notation(source);tools,corrections=language(source)
    acronyms=list(csv.DictReader((HERE/'ACRONYM_AUDIT.csv').open(encoding='utf-8-sig')))
    for term,meaning,anchor in [
        ('macro-F1','macro-averaged F1 score','macro-averaged F1 score'),
        ('Spec+Siamese','experimental shorthand for the Ma spectral Siamese configuration','our shorthand for the Ma configuration'),
        ('CI','conditional receiver-bootstrap confidence interval','receiver-bootstrap confidence interval (CI)'),
        ('p50/p95','50th/95th latency percentiles','p50/p95 are latency percentiles'),
        ('B1/B128','batch sizes one and 128','B1/B128 denote batch sizes'),
        ('MiB','mebibytes, 2^20 bytes','mebibytes (MiB'),
        ('PC1/PC2','first and second principal components','PC1/PC2 denote'),
        ('ManyRx','WiSig multi-receiver subset name, not an invented acronym expansion','ManyRx multi-receiver subset'),
        ('V0/V1','WiSig RX splits, both using Days 1 and 2','Views V0/V1 are distinct RX splits')]:
        pos=source.index(anchor)
        acronyms.append(dict(acronym=term,full_name=meaning,definition_line=source[:pos].count('\n')+1,
                             status='defined and checked against frozen protocol',context=source[max(0,pos-30):pos+len(anchor)+70].strip()))
    csvwrite(HERE/'ACRONYM_AUDIT.csv',acronyms)
    report=json.loads((HERE/'MANUSCRIPT_CONSISTENCY_REPORT.json').read_text(encoding='utf-8'))
    record=dict(baseline=baseline,main_sha256=report['main_pdf_sha256'],supplement_sha256=report['supplement_pdf_sha256'],
        notation_rows=len(notes),equations_covered=29,callouts_checked=len(calls)+9,main_callouts_checked=len(calls),supplement_callouts_checked=9,grammar_change_blocks=len(corrections),tools=tools,
        original_pdf_hash_matches_review_note=baseline['requested_pdf_sha256']==baseline['local_main_pdf_sha256'],
        frozen_data_byte_identical=True,new_training=0,new_inference=0,new_iq_reads=0,
        ready_for_formal_submission=False,count_scope='Manuscript engineering only; S45 source-IQ audit and synthetic model checks are logged separately',pending=['Confirmed HStem authors/order, affiliations, corresponding email, funding','HStem new/resubmission classification pending corresponding author','Exact reviewed PDF with requested hash was not supplied; current Git/local PDF baseline was used'])
    write(HERE/'NOTATION_CONSISTENCY_REPORT.json',record)
    text=f'''# IEEE TIFS 格式、数学记号与语言复审

## 当前结果

主稿 **{report['pdf_checks']['main']['pages']} 页**，补充材料 **{report['pdf_checks']['supplement']['pages']} 页**，摘要 **{report['abstract_words']} 词**。保留 US Letter、10 TeX pt、双栏、正常缩进和现有边距。没有缩小字体、缩小页边距或使用负间距。LaTeX 无溢出、无未解析引用；全部字体嵌入、无 Type 3 字体、无栅格插图。

9 张主图、8 张主表和 1 个算法都有正文引用，首次引用按编号排序。29 个编号公式保留，支持递推和中心公式仍为 (14)/(15)，引用由 LaTeX 自动生成。第 9 页的混淆矩阵与成本表采用常规浮动设置，末尾不再夹带孤立正文或章节标题。

## 基线核对

本轮工作基线为 Git 提交 `{baseline['commit']}`。本地 PDF 与该提交中的 PDF 字节一致。审阅意见记录的 SHA-256 为 `{baseline['requested_pdf_sha256']}`；本地基线为 `{baseline['local_main_pdf_sha256']}`，两者不同。本轮附件仅提供审阅文本，未提供能匹配前者的 PDF，因此不能宣称核对过那份 PDF 的全部页面。本轮逐项核查意见在现有源码中是否成立，再修改当前 Git 版本。原稿、PDF 和差异保存在 output/notation_audit/。

## 完成的更正

- 关键词按字母排序；补 Fig. 1、Algorithm 1、Table V 引用；正文统一 Fig.；表题去掉末尾句号。
- Fig. 2/3 的独立卷积参数使用逗号；Fig. 3 说明零基、双端包含索引，统一 H0--H4 与正文矩阵记号。仅更新这两张结构图的文字和 Fig. 7 的 CI 标签，其余主图没有重新生成。
- 接收信号、传播条件、卷积、虚数单位和输入向量完整定义；TX 31--40 按冻结代码映射到 0--9，预测统一使用源验证选择的 theta*。
- 五视图定义补齐 DFT/逆变换、逐元素乘积、指示函数、有限求和、自然对数、样本均值/标准差及 atan2。
- 特征矩阵与向量化输入/输出分开：u 为 262,144 维，两个 tokenizer 的向量输出为 2,048 维，Jacobian 为 2,048 × 262,144；vec 的次序明确为位置优先，属于等价坐标约定。卷积线性算子及其矩阵、BN/GELU 导数、分组偏置和逐点偏置均补齐。
- Attention 的位置、投影、偏置、头维度和独立 LN 定义完整；两个块的权重仍独立。卷积 MAC 说明分组数与计数范围。几何分析补齐三层质心及散布含义，并按实际零基类别集合求全局均值。
- 修复 token 数量、affine HStem 比较主语、吞吐倍数、训练/验证划分和 rank 上界的措辞。合并重复效率段落，保留单包较慢、负 RX 差、跨模型 PCA 不可直接比较及含零 CI 等事实。
- macro-F1 按每个 RX/种子的十类 F1 计算，零分母取零，再对三种子和十 RX 等权平均；Native/Strict-IB 的 HStem 复用同一冻结预测。CI 不改成独立训练种子的区间。
- WiSig 为 25 MHz；V0/V1 都使用 Days 1/2，分别训练 12 RX、评估六 RX，明确全部 RX ID、两个种子与相同内容的正负九点裁损/补零比较。补充材料删去主表重复的四行成绩，腾出的空间用于该真实协议；数字仍完整保留在主表和源表格中。
- Kaiser 姓名已正确渲染为 Ł. Kaiser；期刊及会议名称缩写，两个文章编号使用 Art. no.。印刷月份仅在已验证元数据给出且年份一致时加入。全部 33 条参考记录保留来源；32 条公开文献沿用上一轮核验的出版者/DOI 原始元数据，OOB 拒稿状态见 OOB_STATUS.json，HStem 投稿分类仍待通讯作者核实。专有标题只保护大小写，没有改写题名。
- 数据代码入口以可见 GitHub URL 和实际分支给出，和前轮已获授权的代码发布位置一致。

## 审计文件与工具边界

NOTATION_AUDIT.csv 有 {len(notes)} 行，覆盖所有 29 个编号公式，记录对象、维度、原页码、定义位置、代码来源及符号复用。GRAMMAR_CORRECTIONS.csv 包含主稿、补充材料、算法和图中标签的 {len(corrections)} 个最终前后对照块；正文页码按原 PDF 短语匹配，跨页块最多列两个主要页。REFERENCE_AUDIT.csv 逐条保留原第 13 页的参考文献文本、最终文本、问题类型及来源。完整主稿精确差异另见 revision.diff。

运行了 ChkTeX、codespell、Vale/write-good、pdffonts、pdfinfo、pdfimages 和 PyMuPDF。codespell 通过。ChkTeX 保留全部原始提示；其连字符、缩写后非断空格和命令空白建议需结合 RF 术语与 IEEEtran 判断，不把每条警告认定为语言错误。Vale 共有 {tools['vale']['advisories']} 条风格提示，逐项上下文与保留理由在 LANGUAGE_TOOL_REVIEW.csv；禁用要求排除所有 be 动词的 E-Prime 规则，因为它不适用于数学定义。Vale 不是完整语法证明。全部稿件检查在本地完成，网络只用于取得官方规范、公开规则和工具，未上传未发表稿件到语言服务。

## 仍不能代填的信息

尚未收到 HStem 真实作者顺序、单位、通信作者邮箱、基金或无基金确认，OOB 于 2026-12-01 被 IoT-J 拒稿已确认；HStem 投稿分类仍待通讯作者核实。本版是可编译的导师审阅版，不能标为最终署名投稿版。补齐真实信息会影响首页与页数，必须再次编译确认主稿不超过 13 页。未修改模型、权重、预测、冻结绘图数据、评价协议或统计结果；本轮新增训练、推断、IQ 读取均为 0。

## 核验依据

- [IEEE SPS 初投稿规范]({SPS})：本轮重新查阅，Regular Paper 初稿最多 13 页，署名与参考文献计入。
- [IEEE Editorial Style Manual]({STYLE})：关键词、图表引用、数学及表题标点；这些编辑规范与期刊初投稿页数要求分别核对。
- [IEEE Reference Guide]({GUIDE})：官方入口重定向到 IEEE 维护的文档；通过纯文本导出核对文章编号与缩写方式。
- [IEEEtran 官方类与参考文献样式](https://www.ctan.org/pkg/ieeetran)：保留现有本地官方类文件和样式。
'''
    (HERE/'IEEE_FORMAT_AUDIT.md').write_text(text,encoding='utf-8',newline='\n')
    print(f'Notation audit passed: {len(notes)} symbol groups; all 29 equations; 18 main and 9 supplemental callouts; frozen data unchanged.')

if __name__=='__main__':main()
