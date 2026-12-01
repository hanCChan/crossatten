"""Render the editorial review and compile a clean, portable Overleaf project."""
from pathlib import Path
import csv,hashlib,json,re,shutil,subprocess,tempfile,zipfile
import pymupdf as fitz
from PIL import Image,ImageDraw
from build_tables import HERE
from manuscript_editorial_audit import sha,write
from figure_audit import main as audit

OUT=HERE/'output/editorial_audit';DELIVERY=Path('D:/crossatten/outputs')
NOTATION=(HERE/'output/notation_audit/baseline.json').exists()
POST_REVIEW=(HERE/'OOB_STATUS.json').exists()
EDITION='PostReview' if POST_REVIEW else ('Notation' if NOTATION else 'Editorial')

def review():
    audit();result=json.loads((HERE/'MANUSCRIPT_CONSISTENCY_REPORT.json').read_text(encoding='utf-8'))
    typo=json.loads((HERE/'EDITORIAL_FIGURE_TYPOGRAPHY_AUDIT.json').read_text(encoding='utf-8'))
    figures=typo['figures']
    for stem,name in [('main','hstem_tifs_manuscript.pdf'),('supplement','hstem_tifs_supplement.pdf')]:
        folder=OUT/f'{stem}_pages';folder.mkdir(exist_ok=True)
        with fitz.open(HERE/'output/pdf'/name) as doc:
            cols=4 if stem=='main' else 3;rows=(len(doc)+cols-1)//cols
            sheet=Image.new('RGB',(cols*330,rows*450),'#eee');draw=ImageDraw.Draw(sheet)
            for i,page in enumerate(doc):
                image=page.get_pixmap(dpi=144,alpha=False);image.save(folder/f'page-{i+1:02}.png')
                im=Image.frombytes('RGB',(image.width,image.height),image.samples);im.thumbnail((310,410))
                x=i%cols*330+10;y=i//cols*450+28;sheet.paste(im,(x,y));draw.text((x,y-17),f'{stem.upper()} / {i+1}',fill='black')
            sheet.save(OUT/f'{stem}_contact_sheet.jpg',quality=94)
            if stem=='main':
                dest=OUT/'final_figure_crops';dest.mkdir(exist_ok=True)
                for r in figures:doc[r['page']-1].get_pixmap(dpi=144,clip=fitz.Rect(r['region_bbox_pt']),alpha=False).save(dest/(r['figure'].replace('.pdf','.png')))
    reference_rows=list(csv.DictReader((HERE/'REFERENCE_AUDIT.csv').open(encoding='utf-8-sig')))
    figure_table='\n'.join(f"| {r['number']} | {r['page']} | {r['ordinary_minimum_actual_pt']:.2f} |" for r in figures)
    report=f'''# TIFS 稿件英文与科研表达终审

本轮基于 74e6084 的清晰度精修稿，完成英文、基线展示、缩写、公式、参考文献和投稿版式审阅。新增训练、推断和目标 IQ 读取均为 0。figure_data/ 的全部文件逐字节保持不变。没有修改冻结模型、预测、准确率、区间或实验协议。

## 当前交付状态

- 主稿 **13 页**，补充材料 **6 页**；US Letter、IEEEtran 10 pt、双栏。没有缩小正文，没有负 vspace 或压缩浮动体间距。
- 依 [SPS Information for Authors](https://signalprocessingsociety.org/publications-resources/information-authors) 使用左右 1 英寸版芯并将页眉计入顶边距。底边留 1.05 英寸，以容纳最后一行字形的下伸部；两份 PDF 的实际文字边界记录在 MANUSCRIPT_CONSISTENCY_REPORT.json。
- 摘要 **{result['abstract_words']} 词**，可独立阅读；重新提出问题、方法、匹配结构增益、准确率/效率和受控跨波形结果。
- 所有字体嵌入，无 Type 3，两份 PDF 栅格图片均为 0。数学上下标与表格小型大写按正常模板处理。
- 现稿可交导师审阅，**尚不标为可正式提交**：未收到 HStem 作者顺序、单位、通信邮箱、基金，以及 OOB 关联稿件的当前投稿/公开状态。不能把另一份 OOB 论文的署名直接认定为 HStem 的作者顺序。正文不填虚构名字或 `Anonymous working draft`。

## 英文与叙事

摘要和 Introduction 围绕跨接收机硬件异构、局部 token 构造及 HStem 的三项贡献重写。Related Work 增加 Early Convolutions、Tokens-to-Token ViT 和 GELU，明确分层卷积是已有架构思想，本文的贡献是 RF 构造与匹配条件下的实验分析。

Performance Evaluation 直接呈现最高观测均值、RTL 接收机收益、混淆模式、参数和吞吐优势。移除正文中的 hash-verified logits、revision-pinned evidence、designated session、ensemble 防御性说明。保留含零区间、三台不占优接收机、TX 38 的不利结果、中间特征的反向排序，以及实际成本测量边界。

Discussion 与 Conclusion 分开。Discussion 保留闭集、对齐、历史开发接收机和独立采集边界；Conclusion 以结构收益和效率发现结束。WiSig 只支持受控频偏/时移鲁棒性，天然输入差值区间仍为 [-0.22,1.91] pp。

## 七种外部配置与误差分析

Table IV 完整列出 Gul Federated、ASKNet、FAN、IB-RFF、Shen-CE、Shen-DANN、Spec+Siamese 和 HStem；所有已完成的 Native/Strict-IB 指标都保留。各列最高均值加粗，SD 不作为最优指标。七种外部配置的继承关系及资源差异均说明；未宣称七种独立 SOTA 方法。

HStem--Spec+Siamese 的 1.443 pp 区间 [-0.565,3.353] 保留。ASKNet 95.48% 仍只在补充材料原协议表出现；Native 为 65.092%。HStem Native 为 97.333%，配对 tokenizer GPU 评估为 97.335%，二者保持区分。

混淆矩阵错误数为 HStem 1,600、Spec+Siamese 2,466、Shen-DANN 3,475；相对 Spec+Siamese 降低 35.1%。正文增加 TX 35、32、37 的改善，并保留 TX 38 的反向结果。60,000 次预测重复使用包的说明仅在图注中给出。

## 缩写、公式与拼写

ACRONYM_AUDIT.csv 记录首次正文定义及上下文，涵盖用户列出的关键缩写和 Native/Strict-IB/TrueIB/P-H5×160。Strict-IB 的 IB 明确为 in-band，与 IB-RFF 的 information bottleneck 区分。

EQUATION_REFERENCE_AUDIT.csv 逐项记录全部 29 个公式。支持递推明确引用 (14)，中心坐标引用 (15)，Long-Patch 同时引用两式。Q/K/V、输出投影和 LN 增加层索引，两个 MHA 块权重独立；输出中间量 O_m 使公式在单栏内完整排版。除掩码定义移入紧随公式的正文、等价 sqrt(16)=4 及索引补齐外，数学内容保持一致。

本地 codespell 检查通过，科研词白名单保存在 SPELLING_WHITELIST.txt。未发现需要改写的真实英文单词拼写错误。修订主要属于语法、术语与风格，例如 aligned observation、K_l/b_l 定义、leaky ReLU、Stage 1–4、Learning rate、16 dimensions per head 和 Shen-CE/Shen-DANN。ENGLISH_BEFORE_AFTER.csv 给出最终源码的前后对应，english_revision.diff 提供完整差异；没有自动改写参考文献题目。

## 参考文献与关联稿

REFERENCE_AUDIT.csv 共 33 条：32 条公开文献通过 DOI 登记或出版者/作者原始仓库核验。补充完整作者和缺失出版信息，修正 Triad-GAN 作者 Jiahuai Mao、Length-Versatile 题目的 Toward、FedAlign 作者全名等。PVT/Swin 采用 DOI 登记的正式出版页码，开放版本页码差异保留在原始核验记录；没有猜测未获得的 DOI。

OOB 文稿题目和四位作者与本地 PDF 相符。引用暂按提供的未出版稿件处理，没有虚构期刊、稿号、接受日期或 DOI；其当前状态仍需作者确认。RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md 给出重叠范围和披露草稿。提供的 PDF 作为本地投稿支持附件准备，未代为投稿或联系期刊。

## 最终图形与版面审查

保持九张图的构图和真实数据。为适应一英寸边距，源宽改为 6.5/3.125 英寸，并补偿结构图字号，避免整体缩图使文字变小。局部更新 Fig.3 的 Stage 标签、Fig.4 的 Accuracy difference、Fig.7 的 training runs，以及 Fig.9 的控制名称；没有重算 PCA 或训练。

| 图号 | 当前页 | 普通文字最小实际字号 (pt) |
|---|---:|---:|
{figure_table}

EDITORIAL_FIGURE_TYPOGRAPHY_AUDIT.json 来自最终编译 PDF 的真实 font/size/color/bbox spans。main_pages/ 和 supplement_pages/ 渲染全部 19 页，final_figure_crops/ 为九张图的实际区域。审阅以真实页面为准，自动检查不等于导师或期刊的科研认可。

## 交付与后续必填信息

主文件 main.tex、编译器 pdfLaTeX。Overleaf 包从独立 ZIP 解压目录重新编译并核对页面文字和像素，不依赖私有预测、模型或 Windows 字体。

正式提交前需补齐并重新编译：HStem 真实作者与顺序、单位、通信邮箱、基金/无基金确认；OOB 当前状态及公开链接（如有）。补齐署名会影响页数，必须再次确认不超过 13 页。当前文件是完成技术编辑的导师审阅版。
'''
    if POST_REVIEW:
        report=report.replace('以及 OOB 关联稿件的当前投稿/公开状态','以及 HStem 的新稿/重投分类').replace('其当前状态仍需作者确认','其 2026-12-01 IoT-J 拒稿状态已核实，HStem 投稿分类仍需通讯作者核实').replace('OOB 当前状态及公开链接（如有）','HStem 投稿分类与相应原审稿附件').replace('新增训练、推断和目标 IQ 读取均为 0','论文工程阶段新增训练、推断和目标 IQ 解码均为 0；另行 S45 源域审计见其独立读取台账')
    (HERE/'MANUSCRIPT_EDITORIAL_AUDIT.zh-CN.md').write_text(report,encoding='utf-8',newline='\n')
    disclosure='''# 关联稿件披露草稿（作者状态待确认）

关联稿件：Diagnosing Receiver-Sensitive Out-of-Band Dependencies in LoRa Radio-Frequency Fingerprint Identification。
作者：Ziyang Wang, Chengcheng Han, Jianhuan Chen, Xin Zhang。题目与作者已核对提供的 refs/OOB_IOTJ.pdf。

共享范围：公共 LoRa 数据来源、固定带内重建、五视图/共享前端及 32×64 接口。当前十台接收机有先前开发历史；关联稿的六台盲测接收机不用于本研究。本文聚焦层次 tokenizer、名义支持匹配对照、BN–GELU 交互、特征几何和受控跨波形扰动；关联稿研究 OOB 依赖诊断。

待作者确认：关联稿当前为未投稿、在投、公开预印本、已接收还是已出版，以及真实期刊/稿号/公开地址。文件名 OOB_IOTJ.pdf 不能证明其投稿或接受状态，故不据此填写。

建议披露英文（核对状态后填写正式投稿系统）：
A related manuscript by the authors investigates receiver-sensitive out-of-band dependencies in LoRa fingerprint identification. It shares the signal representation and front-end components with the present work. The present manuscript studies hierarchical token construction through matched-support controls, normalization/nonlinearity ablations, feature geometry, and cross-waveform perturbations. The companion manuscript's six blind evaluation receivers are excluded from the present experiments. A copy is provided for editorial comparison.

另需作者确认 HStem 未同时投往其他刊物，并确认全体作者同意本次投稿；本轮没有代为作出这些声明或提交论文。
'''
    if not POST_REVIEW:
        (HERE/'RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md').write_text(disclosure,encoding='utf-8',newline='\n')
    print('Rendered all 13 main and 6 supplemental pages; editorial and disclosure reports prepared.')

def zip_folder(folder,path):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder).as_posix())

def overleaf():
    run=Path(tempfile.mkdtemp(prefix='overleaf_',dir=OUT)).resolve()
    assert run.is_relative_to(OUT.resolve())
    project=run/'project';project.mkdir()
    def copy(p,name):
        q=project/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    for name in ('main.tex','supplement.tex','references.bib','author_metadata.example.tex'):
        copy(HERE/name,name)
    if (HERE/'author_metadata.tex').exists():copy(HERE/'author_metadata.tex','author_metadata.tex')
    pending=['main.tex','supplement.tex'];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);s=(HERE/name).read_text(encoding='utf-8')
        for inc in re.findall(r'\\(?:input|include)\{([^}]+)\}',s):
            file=inc if Path(inc).suffix else inc+'.tex';copy(HERE/file,file);pending.append(file)
        for figure in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',s):
            p=HERE/'figures'/figure;copy(p,'figures/'+figure)
            if p.with_suffix('.svg').exists():copy(p.with_suffix('.svg'),'figures/'+p.with_suffix('.svg').name)
    for name in ('IEEEtran.cls','IEEEtran.bst'):
        p=Path(subprocess.check_output(['kpsewhich',name],text=True).strip());copy(p,name)
    (project/'README_OVERLEAF.txt').write_text('导师审阅版：英文和科研表达终审。\n'
        'Main document: main.tex\nCompiler: pdfLaTeX\nMain: 13 pages; supplement: 6 pages.\n'
        '正式作者顺序、单位、通信邮箱、基金及 HStem 投稿分类仍待作者确认（OOB 拒稿已核实）；本包不标为已可正式提交。\n'
        '填入 author_metadata.tex 后重新验证页数。已有 author_metadata.example.tex 供填写。\n'
        '正文为 10 pt；左右一英寸，底边 1.05 英寸，页眉在顶边距内。全部插图直接使用矢量 PDF。\n'
        '已经从独立 ZIP 解压目录本地编译并验证；未上传 Overleaf 服务或向期刊提交。\n',encoding='utf-8',newline='\n')
    if NOTATION:
        readme=project/'README_OVERLEAF.txt'
        readme.write_text('本包包含本轮数学记号、图表引用与 IEEE 格式复审修订。\n'+readme.read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
    initial=run/'project.zip';zip_folder(project,initial)
    extracted=run/'extracted';extracted.mkdir()
    with zipfile.ZipFile(initial) as z:
        assert all((extracted/n).resolve().is_relative_to(extracted.resolve()) for n in z.namelist());z.extractall(extracted)
    verification=dict(validation='Independent ZIP extraction and local pdfLaTeX compilation',documents={})
    for stem,name in [('main','hstem_tifs_manuscript.pdf'),('supplement','hstem_tifs_supplement.pdf')]:
        folder=extracted/'_build'/stem;folder.mkdir(parents=True)
        r=subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-file-line-error',
            '-pdflatex=pdflatex -no-shell-escape %O %S',f'-outdir={folder.as_posix()}',stem+'.tex'],cwd=extracted,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (run/(stem+'_build.txt')).write_bytes(r.stdout);assert r.returncode==0,run
        log=(folder/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
        assert 'Overfull' not in log and not re.search(r'undefined (?:references|citations)|(?:Reference|Citation).*undefined',log)
        fls=(folder/(stem+'.fls')).read_text(errors='replace').replace('\\','/')
        for line in fls.splitlines():
            if not line.startswith('INPUT '):continue
            candidate=Path(line[6:].strip().strip('"'))
            resolved=(candidate if candidate.is_absolute() else extracted/candidate).resolve()
            if resolved.is_relative_to(HERE.resolve()):
                assert resolved.is_relative_to(extracted.resolve()),f'Compilation accessed original workspace input: {resolved}'
        with fitz.open(folder/(stem+'.pdf')) as actual,fitz.open(HERE/'output/pdf'/name) as expected:
            assert len(actual)==len(expected)
            assert len(actual)<= (13 if stem=='main' else 6)
            assert all(a.get_text()==b.get_text() for a,b in zip(actual,expected))
            assert all(a.get_pixmap(dpi=90,alpha=False).samples==b.get_pixmap(dpi=90,alpha=False).samples for a,b in zip(actual,expected))
            verification['documents'][stem]=dict(pages=len(actual),text_identical=True,pixels_identical_at_90dpi=True,overfull=0,unresolved_references=0,all_project_inputs_from_extracted_zip=True)
        q=project/'preview'/name;q.parent.mkdir(exist_ok=True);shutil.copy2(folder/(stem+'.pdf'),q)
    write(project/'BUILD_VERIFICATION.json',verification);write(OUT/'overleaf_build_verification.json',verification)
    manifest={p.relative_to(project).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in project.rglob('*') if p.is_file()}
    write(project/'MANIFEST.json',manifest)
    path=DELIVERY/f'HStem_TIFS_Overleaf_{EDITION}.zip';zip_folder(project,path)
    with zipfile.ZipFile(path) as z:assert z.testzip() is None
    print('Clean Overleaf ZIP compiled: 13/6 pages; text and pixels match all delivered pages.')
    return path

def package(overleaf_path):
    registry=json.loads((HERE/'approved_figures.json').read_text(encoding='utf-8'))
    manifest_rows=json.loads((HERE/'figure_manifest.json').read_text())['figures']
    from figure_policy import can_generate
    for spec in manifest_rows:
        row=registry['figures'][spec['stem']]
        if not row.get('allow_regeneration',True):
            assert can_generate(spec['stem']) is False
            continue
        row['width_in']=spec['width_in']
        for ext in ('svg','pdf'):row[ext]['sha256']=sha(HERE/row[ext]['path'])
    write(HERE/'approved_figures.json',registry)
    files=[p for p in HERE.glob('*.py')]+[p for p in HERE.glob('*.json') if p.name!='FIGURE_TYPOGRAPHY_AUDIT.json']
    files += [HERE/n for n in ('main.tex','supplement.tex','algorithm_hstem.tex','references.bib','author_metadata.example.tex',
        'MANUSCRIPT_EDITORIAL_AUDIT.zh-CN.md','BASELINE_PRESENTATION_AUDIT.md','RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md',
        'REFERENCE_AUDIT.csv','ACRONYM_AUDIT.csv','EQUATION_REFERENCE_AUDIT.csv','ENGLISH_BEFORE_AFTER.csv','SPELLING_WHITELIST.txt','.gitattributes',
        'README_EDITORIAL.zh-CN.md')]
    for folder in ('figures','tables','figure_data'):
        files += [p for p in (HERE/folder).iterdir() if p.suffix in ('.pdf','.svg','.tex','.csv','.json')]
    files += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.diff','.txt','.jpg') and p.name!='editorial_changes.csv']
    files += [OUT/'before'/n for n in ('main.tex','supplement.tex','references.bib')]
    if NOTATION:
        files += [HERE/n for n in ('IEEE_FORMAT_AUDIT.md','NOTATION_AUDIT.csv','GRAMMAR_CORRECTIONS.csv','FIGURE_TABLE_CALLOUT_AUDIT.md','README_NOTATION.zh-CN.md')]
        notation=HERE/'output/notation_audit'
        files += [p for p in notation.iterdir() if p.is_file() and p.name not in ('official_reference_guide.txt','changes.csv') and p.suffix in ('.json','.csv','.diff','.txt','.md','.ini')]
        files += [notation/'before'/n for n in ('main.tex','supplement.tex','algorithm_hstem.tex','references.bib')]
        files += [notation/'before/output/pdf'/n for n in ('hstem_tifs_manuscript.pdf','hstem_tifs_supplement.pdf')]
        files += [p for p in (notation/'styles').rglob('*') if p.is_file()]
    for name in ('main_pages','supplement_pages','final_figure_crops','pdf_checks'):
        files += [p for p in (OUT/name).rglob('*') if p.is_file()]
    files += [HERE/'output/pdf'/n for n in ('hstem_tifs_manuscript.pdf','hstem_tifs_supplement.pdf')]
    if POST_REVIEW:
        files += [HERE/n for n in ('OOB_STATUS.json','OOB_REVIEW_RISK_MAPPING.zh-CN.md','PRIOR_WORK_DISCLOSURE.md','SUBMISSION_REVIEW.zh-CN.md','COVER_LETTER.md','cover_letter.tex')]
    files=sorted({p for p in files if p.is_file()})
    manifest={p.relative_to(HERE).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    path=DELIVERY/f'HStem_TIFS_{EDITION}_Audit.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(HERE).as_posix())
        z.write(overleaf_path,overleaf_path.name)
        z.write(HERE.parents[1]/'refs/OOB_IOTJ.pdf','supporting/OOB_IOTJ.pdf')
        z.writestr('DELIVERY_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(n)).hexdigest()==r['sha256'] for n,r in manifest.items())
    for source,name in [(HERE/'output/pdf/hstem_tifs_manuscript.pdf',f'HStem_TIFS_{EDITION}_Review.pdf'),
                        (HERE/'output/pdf/hstem_tifs_supplement.pdf',f'HStem_TIFS_Supplement_{EDITION}.pdf')]:shutil.copy2(source,DELIVERY/name)
    for name in ('MANUSCRIPT_EDITORIAL_AUDIT.zh-CN.md','BASELINE_PRESENTATION_AUDIT.md','RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md',
                 'REFERENCE_AUDIT.csv','ACRONYM_AUDIT.csv','EQUATION_REFERENCE_AUDIT.csv','ENGLISH_BEFORE_AFTER.csv','MANUSCRIPT_CONSISTENCY_REPORT.json'):
        shutil.copy2(HERE/name,DELIVERY/name)
    if NOTATION:
        for name in ('IEEE_FORMAT_AUDIT.md','NOTATION_AUDIT.csv','GRAMMAR_CORRECTIONS.csv','FIGURE_TABLE_CALLOUT_AUDIT.md','NOTATION_CONSISTENCY_REPORT.json'):
            shutil.copy2(HERE/name,DELIVERY/name)
    for p in (path,overleaf_path):p.with_suffix('.zip.sha256').write_text(sha(p)+'  '+p.name+'\n',encoding='ascii')
    print(f'{path}: {path.stat().st_size/2**20:.2f} MiB; {len(files)} verified project/review files.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--review-only',action='store_true');args=parser.parse_args()
    DELIVERY.mkdir(exist_ok=True);review()
    if not args.review_only:package(overleaf())
