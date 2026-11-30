"""Create a traceable design review, print-size comparison, and delivery bundle."""
from pathlib import Path
from datetime import datetime
import hashlib
import html
import json
import re
import shutil
import subprocess
import zipfile

import pymupdf as fitz
from PIL import Image, ImageDraw

from audit_figures import check_figure

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OUT=HERE/'output/reconstruction'
MANUSCRIPT=HERE/'output/pdf/hstem_tifs_manuscript.pdf'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def normalize_main(s):
    # Only the two revised captions and the four declared float lengths differ.
    s=re.sub(r'\\caption\{[^\n]*\}(\s*\n\\label\{fig:(?:architecture|matched-tokenizers)\})',r'CAPTION\1',s)
    s=re.sub(r'^% Keep the expanded architecture plates.*\n','',s,flags=re.M)
    s=re.sub(r'^\\setlength\{\\(?:dbltextfloatsep|dblfloatsep|textfloatsep|floatsep)\}[^\n]*\n','',s,flags=re.M)
    return s

def audit():
    old=(OUT/'before/main.tex').read_text(encoding='utf-8')
    now=(HERE/'main.tex').read_text(encoding='utf-8')
    assert normalize_main(old)==normalize_main(now),'Unexpected scientific-text change'
    assert subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    changed=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith('publication/tifs_hstem/') for p in changed)
    untouched=['cross_receiver_system','receiver_performance','native_efficiency',
               'paired_tokenizers','mechanism_ablations','representation_geometry']
    frozen=[]
    for stem in untouched:
        for ext in ('svg','pdf'):
            file=HERE/'figures'/f'{stem}.{ext}'
            relative=file.relative_to(ROOT).as_posix()
            before=subprocess.check_output(['git','show',f'HEAD:{relative}'],cwd=ROOT)
            assert hashlib.sha256(before).hexdigest()==sha(file),relative
            frozen.append(dict(path=relative,sha256=sha(file),matches_head=True))
    for p in list((HERE/'tables').glob('*'))+list((HERE/'figure_data').glob('*'))+[HERE/'references.bib']:
        rel=p.relative_to(ROOT).as_posix()
        before=subprocess.check_output(['git','show',f'HEAD:{rel}'],cwd=ROOT)
        assert hashlib.sha256(before).hexdigest()==sha(p),rel
    records=[]
    for stem in ['identification_pipeline','matched_tokenizers']:
        records.append(check_figure(HERE/'figures'/f'{stem}.pdf'))
    for file in sorted((OUT/'options').glob('*.pdf')):records.append(check_figure(file))
    doc=fitz.open(MANUSCRIPT)
    assert len(doc)==12
    pages={}
    for page in doc:
        for b in page.get_text('blocks'):
            m=re.match(r'^Fig\.\s+([1-8])\.',b[4].strip())
            if m:pages[int(m[1])]=page.number+1
    assert sorted(pages)==list(range(1,9))
    log=(HERE/'tmp/pdfs/main/main.log').read_text(encoding='utf-8',errors='replace')
    assert 'Overfull' not in log
    assert not re.search(r'(?:Reference|Citation).*undefined|undefined references',log)
    fonts=subprocess.check_output(['pdffonts',str(MANUSCRIPT)],text=True,encoding='utf-8',errors='replace')
    for row in fonts.splitlines()[2:]:
        flags=re.search(r'\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$',row)
        assert flags and flags[1]=='yes' and 'Type 3' not in row,row
    assert sum(len(p.get_images(full=True)) for p in doc)==0
    # The PDF itself is inspected for real font sizes after the gap compaction.
    sizes={}
    for stem in ('identification_pipeline','matched_tokenizers'):
        f=fitz.open(HERE/'figures'/f'{stem}.pdf')
        sizes[stem]=sorted({round(s['size'],2) for b in f[0].get_text('dict')['blocks'] if 'lines'in b for l in b['lines'] for s in l['spans']})
    result=dict(date='2026-11-30',manuscript_pages=12,figure_pages=pages,
                training_runs=0,scientific_text_preserved_except_two_captions=True,
                data_tables_features_references_unchanged=True,
                other_six_figures_identical_to_head=frozen,
                changed_tracked_paths=changed,main_fonts=fonts.splitlines(),
                all_manuscript_fonts_embedded=True,manuscript_raster_images=0,
                overfull_boxes=0,unresolved_references=0,svg_pdf_pairs=records,
                selected_figure_text_sizes_pt=sizes,
                manuscript_sha256=sha(MANUSCRIPT))
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (OUT/'fonts.txt').write_text(fonts,encoding='utf-8')
    return result

def render_pages(result):
    dst=OUT/'manuscript_pages';dst.mkdir(exist_ok=True)
    doc=fitz.open(MANUSCRIPT)
    for i,page in enumerate(doc):
        page.get_pixmap(dpi=140).save(dst/f'page-{i+1:02}.png')
    sheet=Image.new('RGB',(4*370,3*495),'#ededed')
    draw=ImageDraw.Draw(sheet)
    for i in range(12):
        im=Image.open(dst/f'page-{i+1:02}.png');im.thumbnail((352,461))
        x=(i%4)*370+9;y=(i//4)*495
        draw.text((x,y+5),f'PAGE {i+1}',fill='black')
        sheet.paste(im,(x,y+25))
    sheet.save(OUT/'manuscript_contact_sheet.jpg',quality=92)

def review_pdf(result):
    doc=fitz.open()
    for stem,title in [('fig2_A','Fig. 2 / A / selected: vertical main network'),
                       ('fig2_B','Fig. 2 / B: horizontal overview + vertical expansion'),
                       ('fig3_A','Fig. 3 / A / selected: comparison, paths and support'),
                       ('fig3_B','Fig. 3 / B: wide paired architectures + analyses below')]:
        src=fitz.open(OUT/'options'/f'{stem}.pdf')
        pg=doc.new_page(width=612,height=792)
        pg.insert_text((40,28),title,fontsize=11,fontname='hebo')
        pg.insert_text((40,46),'Print at 100%: artwork width is exactly 7.10 inches.',fontsize=9)
        r=src[0].rect
        pg.show_pdf_page(fitz.Rect(50,70,50+r.width,70+r.height),src,0)
        pg.insert_text((40,770),'Editable SVG and vector PDF are included. A and B are different compositions.',fontsize=9)
    for stem,title in [('identification_pipeline','Fig. 2'),('matched_tokenizers','Fig. 3')]:
        pg=doc.new_page(width=1100,height=620)
        pg.insert_text((25,28),title+' / previous and selected / both at manuscript width',fontsize=12,fontname='hebo')
        for x,folder,label in [(25,OUT/'before','Previous'),(565,HERE/'figures','Selected')]:
            pg.insert_text((x,52),label,fontsize=10)
            src=fitz.open(folder/f'{stem}.pdf');r=src[0].rect
            pg.show_pdf_page(fitz.Rect(x,70,x+r.width,70+r.height),src,0)
    for n in (2,3):
        src=fitz.open(MANUSCRIPT);number=result['figure_pages'][n]
        pg=doc.new_page(width=612,height=792)
        pg.show_pdf_page(pg.rect,src,number-1)
    pg=doc.new_page(width=612,height=792)
    lines=[
        'HStem figure reconstruction / review record',
        '',
        'Selected: Fig. 2 A and Fig. 3 A.',
        'The vertical network preserves one upward computation path.',
        'HStem is expanded separately from the familiar MHA mechanism.',
        'The two tokenizers have shared inputs and equal output interfaces.',
        '',
        'Verification:',
        '12 manuscript pages; 8 numbered figures; 0 new training runs.',
        '0 embedded raster images in the manuscript and formal figure PDFs.',
        'All manuscript PDF text fonts embedded; no Type 3 fonts.',
        'No overfull boxes or unresolved references in the final LaTeX log.',
        'Main labels: 8.52 pt; panel labels: 9.23 pt.',
        'Other 6 figures are byte-identical to the starting revision.',
        'Tables, feature JSON, bibliography and model code are unchanged.',
        '',
        'Scientific details checked:',
        'Three Conv1D-BN-GELU stages, then affine Conv1D.',
        'Two four-head self-attention blocks with independent weights.',
        'Q/K/V -> scaled dot-product -> concat -> output -> residual add -> LN.',
        'Supports 18, 46, 158, 350; jump 256; overlap 94; first center 127.5.',
        'Only valid convolution taps are drawn; omitted paths are disclosed.',
        'Frequency and time indices are explicitly separated.',
        'Analytic signals are labeled schematic.',
        'Matched GPU 97.335% is kept separate from Native 97.333%.',
        '',
        'The HTML review includes reference-page observations and limitations.',
        'Automated checks complement visual review; they do not certify acceptance.'
    ]
    pg.insert_text((40,45),'\n'.join(lines),fontsize=10,fontname='helv',lineheight=1.5)
    doc.set_metadata({'title':'HStem Figures 2 and 3 - design options and print-size review'})
    doc.save(OUT/'design_review.pdf',garbage=4,deflate=True)
    doc.close()
    rev=fitz.open(OUT/'design_review.pdf')
    previews=OUT/'review_pages';previews.mkdir(exist_ok=True)
    for i,p in enumerate(rev):p.get_pixmap(dpi=100).save(previews/f'page-{i+1:02}.png')

def html_review(result):
    p2=result['figure_pages'][2];p3=result['figure_pages'][3]
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>HStem 插图重构审阅</title>
<style>body{{max-width:1120px;margin:40px auto;padding:0 24px;color:#202326;font:16px/1.7 'Microsoft YaHei',sans-serif}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:34px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bcc2c8;padding:10px;text-align:left}}img{{max-width:100%;height:auto}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:22px}}small{{color:#555}}a{{color:#176bb0}}code{{background:#eef1f5;padding:2px 5px}}@media print{{body{{margin:15mm;font-size:11pt}}h2{{break-after:avoid}}.grid{{display:block}}}}</style>
<h1>HStem Fig. 2 / Fig. 3 插图重构</h1><p>审阅日期：2026-11-30。最终主稿 12 页，新增训练 0 次。只重绘 Fig. 2、Fig. 3；修改对应图注与浮动体间距。正文科学内容、模型实现、冻结表格、特征、参考文献及其余六张图保持不变。</p>
<p><a href="../pdf/hstem_tifs_manuscript.pdf">完整主稿</a> · <a href="design_review.pdf">构图方案及实际印刷尺寸对照 PDF</a> · <a href="audit.json">机器检查记录</a> · <a href="fonts.txt">主稿字体清单</a></p>
<h2>构图选择</h2><table><tr><th>方案</th><th>信息密度与可读性</th><th>科学表达与取舍</th></tr>
<tr><td>Fig. 2 A，采用</td><td>三栏分工；主网络自下而上，RF 表示和两种局部展开独立组织。正文标签 8.52 pt，子图标号 9.23 pt。</td><td>HStem 四阶段有独立外框；第四阶段仿射与前三阶段区分；注意力残差位于模块外侧。两层 MHA 具有独立权重。压缩纵向空白后仍保留明确箭头。</td></tr>
<tr><td>Fig. 2 B</td><td>横向单条总览，下方纵向展开 HStem 和 MHA；并非原版的三条横向流水线。</td><td>全局路径更短，但 RF 波形和局部窗口信息弱于 A，且容易让 attention 与 HStem 获得相同视觉权重。</td></tr>
<tr><td>Fig. 3 A，采用</td><td>左侧两种 tokenizer 并列向上，右侧为局部路径，底部共用支持区间。两条路径起点、终点一致。</td><td>显示真实核扇入，而非假想全连接。支持、跳距、重叠、首中心、padding 及匹配 GPU 指标均保留。</td></tr>
<tr><td>Fig. 3 B</td><td>上部宽幅结构对照，下部并排解释局部路径及几何；文字维持印刷字号。</td><td>架构对照更舒展，但上下跳读与纵向占用增加；同等双栏宽度下 A 更紧凑。</td></tr></table>
<p>方案选择由本轮实际渲染和审阅作出，尚未记录用户的方案选择或期刊接受意见。两套备选均保留可编辑源文件。</p>
<div class="grid"><section><h2>Fig. 2 A</h2><a href="options/fig2_A.svg">SVG</a> · <a href="options/fig2_A.pdf">PDF</a><img src="options/fig2_A.png"></section><section><h2>Fig. 2 B</h2><a href="options/fig2_B.svg">SVG</a> · <a href="options/fig2_B.pdf">PDF</a><img src="options/fig2_B.png"></section><section><h2>Fig. 3 A</h2><a href="options/fig3_A.svg">SVG</a> · <a href="options/fig3_A.pdf">PDF</a><img src="options/fig3_A.png"></section><section><h2>Fig. 3 B</h2><a href="options/fig3_B.svg">SVG</a> · <a href="options/fig3_B.pdf">PDF</a><img src="options/fig3_B.png"></section></div>
<h2>实际阅读的参考图</h2><p>以下指定 PDF 均于本轮下载，使用 Poppler 渲染，并查看生成图像。<a href="references/manifest.json">下载地址、页码及 SHA-256</a> 已记录。构图借鉴没有向 HStem 添加参考模型的 FFN、decoder、cross-attention 或 softmax 分类层。</p>
<table><tr><th>原始论文和实际页序</th><th>从图形获得的观察</th><th>本稿采用方式</th></tr>
<tr><td><a href="https://arxiv.org/pdf/1706.03762">Attention Is All You Need</a>：PDF 第 3 页 Fig. 1；第 4 页 Fig. 2</td><td>主网络向上计算；算子使用不同颜色；重复单元有独立边界；残差绕行。注意力投影、注意力本体、拼接分开表示。</td><td>Fig. 2 A 的纵向网络和外侧 identity 旁路；功能配色；四头计算用并行堆叠符号。没有复制其 encoder-decoder 或 FFN。</td></tr>
<tr><td><a href="https://arxiv.org/pdf/2103.15808">CvT</a>：PDF 第 3 页 Fig. 2</td><td>横向分阶段总览与右侧纵向模块展开并用；数据张量与算子不同形；分层卷积嵌入获得明确视觉地位。</td><td>方案 B 采用横向总览＋纵向 HStem；方案 A 保留独立局部模块。未添加 CvT 的 class token 或 convolutional QKV。</td></tr>
<tr><td><a href="https://arxiv.org/pdf/2512.12070v1">Ma 等，Towards Channel-Robust and Receiver-Independent RFFI</a>：PDF 第 3、4、5、6、11 页</td><td>第 3 页波形和时频图标明物理坐标，设备、数据集、处理和分类网络采用不同图形；第 4 页区分训练阶段与推断；第 5、6 页显式画出共享权重、特征提取、分类和损失分工；第 11 页多色定量图保留实际坐标、逐 SDR 和不利条件。</td><td>Fig. 2 将信号与算子分开，频谱通道独立标频率索引。算子配色增加到六种。其余六图保留冻结表达；未引入 Ma 的孪生训练或损失。</td></tr></table>
<img src="references/architecture.jpg"><img src="references/ma-scenes.jpg"><img src="references/ma-network-results.jpg">
<h2>科学内容审阅</h2><ul><li>五视图构造：RMS → FFT → TrueIB mask → IFFT，随后在重构 IQ 上构造 I、Q、A、φ 及频谱 S。I、Q、A、φ 采用时间采样索引，S 采用 fftshift 的频率索引。波形明确标记 schematic，没有使用评估数据或虚构冻结特征。</li>
<li>共享 CNN 为两个 stride-1 Conv1D（核 7、5），各接 BN 和 LeakyReLU。HStem 前三阶段为核 8／步长 4／padding 2 的 Conv1D + BN + GELU；第四阶段为核 4／步长 4 的仿射 Conv1D。</li>
<li>MHA 符合 PlainMHA 实现：四头、每头 16 维、Q/K/V 投影、softmax(QKᵀ/4)V、Concat、输出投影、identity residual add 和 LN。两次重复使用不同权重。图中 softmax 仅为注意力运算，预测端为 10 个 logits。</li>
<li>Long-Patch 为 8-group、核 340、步长 256、padding 42 的卷积和 64→64 pointwise 混合。图中 HStem 局部路径来自真实核索引：h4[1] → h3[4:7] → h2[14:33] → h1[54:137] → h0[214:553]。选取一条有效扇入示例，各行给出全部参与区间，未画出的路径有明确说明。</li>
<li>名义支持依次为 18、46、158、350；相邻 token 的跳距为 256，重叠 94；首中心 127.5。token 0 名义区间 [-47,302]，token 1 为 [209,558]。支持几何为五视图坐标且 BN 冻结，不能当作完整物理 IQ 的依赖边界。</li>
<li>HStem 97.335%／133,690 参数与 Long-Patch 94.500%／138,346 参数属于匹配 GPU 评估；Native HStem 97.333% 保留在原结果章节，未混用。</li></ul>
<h2>字体、矢量与冻结检查</h2><p>四种方案和两张正式图均通过 PDF 字体嵌入、无 Type 3 字体、无嵌入位图检查；SVG 保留可编辑文字与图层，数学表达以 STIX 路径保存。主稿全部文字字体嵌入，位图数量为 0。最终 LaTeX 日志无 overfull box 或未解析引用。主稿标签字体保持 Times New Roman；文字字号在压缩空白时没有等比例缩小。</p>
<p>主要文字 8.52 pt，子图标题 9.23 pt，次级标签多为 7.81 pt，少量路径与说明为 7.46 pt。检查覆盖实际输出 PDF 的字号和字形；这些结果不等于期刊合规或接收认证。</p>
<p>对未改六图、表格、特征 JSON、参考文献均进行逐字节 SHA-256 比对。正文比较仅排除两段图注、四项浮动体间距和相应排版注释，其他内容完全一致。未运行训练、数据生成、特征提取或评估。</p>
<h2>实际主稿页面</h2><p>Fig. 2 位于第 {p2} 页，Fig. 3 位于第 {p3} 页。下图来自完整重新编译的主稿，所有 12 页均已渲染；应以 PDF 100% 印刷尺寸复核文字和箭头。</p><div class="grid"><img src="manuscript_pages/page-{p2:02}.png"><img src="manuscript_pages/page-{p3:02}.png"></div><img src="manuscript_contact_sheet.jpg">
<h2>重建方式与交付范围</h2><p>运行 <code>python reconstruct_schematics.py --install</code> 生成四种方案并安装选中图；原有 <code>draw_schematics.py</code> / <code>export_vector.py</code> 已接入新构图，后续常规重建不会覆盖回旧版。运行 <code>python -c "from build_pdfs import build; build('main','hstem_tifs_manuscript.pdf')"</code> 编译 12 页主稿，再运行 <code>python review_reconstruction.py</code> 重建本审阅包。</p><p>此次未重做 Fig. 1 和 Fig. 4–8，颜色与统计表达保持原版；本轮未重新核定或修改期刊投稿规则。构图审阅为本助手对渲染图的人工式视觉检查，并非独立第三方审稿。</p></html>'''
    (OUT/'RECONSTRUCTION_REVIEW.zh-CN.html').write_text(report,encoding='utf-8')

def bundle():
    archive=HERE/'output/hstem_figure_reconstruction.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        # Preserve the folder structure so report links and rebuild scripts work.
        for folder in [HERE/'figures',HERE/'tables',HERE/'figure_data',OUT]:
            for p in folder.rglob('*'):
                if not p.is_file() or 'review_pages' in p.parts or p.suffix=='.zip':continue
                z.write(p,p.relative_to(HERE))
        for p in [MANUSCRIPT,HERE/'main.tex',HERE/'references.bib',HERE/'draw_schematics.py',
                  HERE/'reconstruct_schematics.py',HERE/'review_reconstruction.py',HERE/'prepare_reconstruction.py',
                  HERE/'SCHEMATIC_EVIDENCE.json',HERE/'RECONSTRUCTION_README.txt',
                  HERE/'build_pdfs.py',HERE/'build_tables.py',HERE/'export_vector.py',HERE/'paper_style.py',
                  HERE/'audit_figures.py',HERE/'build_review.py']:
            z.write(p,p.relative_to(HERE))
    print(f'Delivery: {archive} ({archive.stat().st_size/1048576:.1f} MiB)')

def main():
    result=audit()
    render_pages(result)
    review_pdf(result)
    html_review(result)
    bundle()
    print(json.dumps({k:result[k] for k in ('manuscript_pages','figure_pages','manuscript_raster_images','selected_figure_text_sizes_pt')},indent=2))

if __name__=='__main__':main()
