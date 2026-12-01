"""Purpose-composed RF system and tokenizer plates, editable SVG + Inkscape PDF."""
from pathlib import Path
from xml.sax.saxutils import escape
import math,re
import numpy as np
from reconstruct_schematics import text as base_text,rect,line,path,circle,group,mathsvg as base_mathsvg,trace
from paper_style import INK,GRAY,WIDTH,COLUMN

RF='#C7DFF0';HS='#D5E8BD';AT='#F6D2A9';NM='#F6E7AB';PJ='#DDD3ED';PINK='#F1CDD4'
GREEN='#517937';BLUE='#2877A9';ORANGE='#B66126';RULE='#aeb6bc'

# 720 SVG units map to 511.2 PDF pt. A 13.5-unit module label
# therefore prints at 9.59 pt before the small IEEEtran inclusion scale.
def text(x,y,s,size=12,anchor='middle',color=INK,weight='normal'):
    return base_text(x,y,s,max(11.5,size),anchor,color,weight)

def block(x,y,w,h,label,fill,sub=None,size=13.5):
    p=[rect(x,y,w,h,fill)]
    if sub:
        p += [text(x+w/2,y+h/2-3,label,max(size,13.5),weight='bold' if label=='HStem' else 'normal'),text(x+w/2,y+h/2+12,sub,12.7)]
    else:p += [text(x+w/2,y+h/2+4.5,label,max(size,13.5))]
    return p

def mathsvg(x,y,expression,size=12):
    return base_mathsvg(x,y,expression,size*7.1/WIDTH)

def write(file,w,h,title,description,layers):
    width=WIDTH if w==720 else COLUMN
    file.parent.mkdir(parents=True,exist_ok=True)
    groups=''.join(f'<g id="layer-{i}" inkscape:groupmode="layer" inkscape:label="{escape(name)}">'+''.join(parts)+'</g>' for i,(name,parts) in enumerate(layers))
    # Preserve the approved physical type sizes when using SPS one-inch margins.
    ratio=(7.1/WIDTH) if w==720 else (3.48/COLUMN)
    groups=re.sub(r'font-size="([0-9.]+)"',lambda m:f'font-size="{float(m[1])*ratio:.5f}"',groups)
    file.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
      width="{width}in" height="{width*h/w:.8f}in" viewBox="0 0 {w} {h}" font-family="Times New Roman" stroke-linejoin="round" stroke-linecap="round">
      <title>{escape(title)}</title><desc>{escape(description)}</desc><defs>
      <marker id="arrow" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L6 3 L0 6 Z" fill="{INK}"/></marker>
      <pattern id="padding" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M0 6 L6 0" stroke="{GRAY}" stroke-width=".6"/></pattern></defs>
      <rect width="{w}" height="{h}" fill="white"/>{groups}</svg>''',encoding='utf-8',newline='\n')

def heading(x,y,label,right):return [text(x,y,label,14.1,'start'),line(x,y+6,right,y+6,stroke=RULE,sw=.75)]

def tensor(x,y,w,h,color=HS,n=8,focus=True):
    p=[path(f'M{x} {y} l7 -6 h{w} l-7 6',sw=.65,fill='white'),
       path(f'M{x+w} {y} l7 -6 v{h} l-7 6 Z',sw=.65,fill=color),rect(x,y,w,h,color,INK,.7)]
    for i in range(1,n):p.append(line(x+w*i/n,y,x+w*i/n,y+h,stroke='#88a677',sw=.4))
    if focus:p += [rect(x+w*.18,y,w*.38,h,'none',GREEN,1)]
    return p

def board(x,y,scale=1):
    p=[path('M6 10 V-3 L13 -10',stroke=BLUE,sw=1.5),rect(0,10,34,27,RF,INK,1.2),rect(9,16,17,13,'white',INK,1)]
    p += [line(v,37,v,42,stroke=ORANGE,sw=1) for v in (5,11,17,23,29)]
    return group(p,x,y,scale)

def receiver(x,y,scale=1):
    return group([path('M5 6 V-8 L11 -14',sw=1.3),path('M0 7 L6 2 H37 L31 7 Z',sw=1.1,fill=RF),
      rect(0,7,31,22,'white',INK,1.2),path('M31 7 L37 2 V24 L31 29Z',sw=1,fill=RF),circle(6,15,2,RF),
      line(12,13,26,13,sw=1),line(12,17,26,17,sw=1)],x,y,scale)

def database(x,y):
    return group([path('M0 4 V27 C0 34 35 34 35 27 V4',sw=.8,fill=RF),
       path('M0 14 C0 21 35 21 35 14 M0 24 C0 31 35 31 35 24',sw=.65),
       '<ellipse cx="17.5" cy="4" rx="17.5" ry="5" fill="white" stroke="#202326" stroke-width=".8"/>'],x,y)

def net_icon(x,y):return group(tensor(0,8,13,24,HS,3,False)+tensor(18,3,9,29,HS,3,False)+tensor(32,-1,6,33,PJ,2,False),x,y)

def system(file,alternative=False):
    p=heading(8,15,'(a) Source training and selection',350)
    p+=heading(98,156,'(b) Held-receiver inference',350)
    p += [board(10,44,.65),board(19,55,.68),board(29,66,.72),text(44,113,'10 enrolled',13),text(44,128,'LoRa TXs',13)]
    p += [receiver(111,45,.8),receiver(124,52,.8),text(134,93,'5 source RXs',13),database(202,48),text(220,99,'Labeled data',13),net_icon(297,47)]
    p += [path('M57 75 Q80 26 111 40',arrow=True),line(157,64,193,64,True),line(241,64,291,64,True),
          text(310,101,'Fit HStem',13)]
    # Shared TX set has its own explicit branch into held-receiver acquisition.
    p += [path('M58 89 H84 V171 Q84 190 111 190',arrow=True),receiver(115,192,.9),text(132,238,'Held RX',13)]
    n=np.arange(96);z=np.exp(1j*(n*n*.004-n*.35))
    p += trace(z.real,180,198,65,7,BLUE)+trace(z.imag,180,217,65,7,ORANGE)
    p += [text(211,239,'IQ schematic',11),line(156,207,176,207,True),line(249,207,290,207,True),net_icon(297,190),
          text(311,238,'Frozen model',13),path('M312 106 V180',arrow=True,dash='4 3'),
          text(316,145,'Weights',11.5,'start'),line(316,224,316,250,True),text(310,266,'TX identity',13.5)]
    write(file,360,275,'Cross-receiver LoRa fingerprint identification','Solid links carry data; dashed link transfers selected weights. Selection and held-RX exclusions are stated in the caption. Device icons are schematic.',[('Physical system and fold separation',p)])

def stage_detail(x=550,y=131):
    p=heading(x,y,'(c) Local stage',x+160)
    # Two true, overlapping windows, each eight taps wide and shifted by four.
    for i in range(12):p.append(rect(x+3+12.2*i,y+140,10,10,'white',RULE,.5))
    p += [rect(x+1,y+137,96,16,'none',GREEN,1),rect(x+50,y+134,96,22,'none',BLUE,1),
          text(x+77,y+173,'k = 8, s = 4, p = 2',10.5)]
    p += [path(f'M{x+12} {y+136} L{x+57} {y+118} M{x+91} {y+136} L{x+97} {y+118}',sw=.7),
          path(f'M{x+57} {y+133} L{x+57} {y+118} M{x+139} {y+133} L{x+97} {y+118}',stroke=BLUE,sw=.7)]
    p += block(x+47,y+95,61,22,'Conv1D',HS)
    p += [line(x+77,y+95,x+77,y+86,True)]+block(x+47,y+62,61,22,'BN',NM)
    p += [line(x+77,y+62,x+77,y+53,True)]+block(x+47,y+29,61,22,'GELU',HS)
    p += [line(x+77,y+29,x+77,y+21,True)]
    return p

def backbone():
    p=[rect(10,114,522,182,'#f8fbf5',GREEN,.8)]
    p += [text(22,131,'(b) Hierarchical RF tokenizer',14.1,'start',weight='bold'),text(520,131,'positions × channels',11.5,'end')]
    nodes=[(21,102,24,8192,32),(152,84,32,2048,48),(269,70,38,512,64),(374,54,38,128,64),(462,40,38,32,64)]
    for i,(x,w,h,n,c) in enumerate(nodes):
        p += tensor(x,160,w,h,RF if i==0 else PJ if i==4 else HS,max(3,10-i*2),i<4)
        p += [text(x+w/2,217,f'{n:,} × {c}',12.7)]
        if i:
            px,pw,ph,_,_=nodes[i-1]
            p += [path(f'M{px+pw+7} 159 L{x} 160 L{x} {160+h} L{px+pw+7} {160+ph-6}Z',stroke=GREEN,sw=.5,fill='#eaf3e2'),
                  line(px+pw+9,176,x-2,176,True),text(x+w/2,239,f'Stage {i}',13.5),
                  text(x+w/2,255,'k=8, s=4, p=2' if i<4 else 'k=4, s=4, p=0',11.5),
                  mathsvg(x+w/2,266,rf'R_{{{i}}}={ [18,46,158,350][i-1] }',12.7)]
    p += [text(71,239,'Shared-CNN',12.7),text(71,255,'features',12),mathsvg(71,266,r'R_0=11',12.7)]
    return p

def architecture(file,data=None,alternative=False):
    if alternative:return architecture_vertical(file)
    p=heading(10,15,'(a) Overall HStem identification pathway',710)
    n=np.arange(80);z=np.exp(1j*(n*n*.004-n*.3))
    p += trace(z.real,12,48,59,6,BLUE)+trace(z.imag,12,66,59,6,ORANGE)
    p += [text(42,93,'Aligned IQ',12.7),line(75,56,87,56,True)]
    p += block(90,34,111,45,'Fixed RF views',RF,'8,192 × 5')
    p += [line(203,56,215,56,True)]+block(219,34,88,45,'Shared CNN',RF,'k = 7, 5')
    p += [line(309,56,323,56,True)]+block(327,34,88,45,'HStem',HS,'32 × 64')
    p += [path('M417 56 H425 V34 H433',arrow=True)]
    for yy,label in [(23,'Linear + position + LN'),(54,'2 × (4-head MHA + Add + LN)'),(85,'Final LN → mean → Linear')]:
        p += block(435,yy,193,22,label,AT)
        if yy<85:p += [line(531.5,yy+22,531.5,yy+29,True)]
    p += [line(630,96,644,96,True)]
    p += [rect(650+5*i,70,4,31-((i*7)%16),PINK,INK,.75) for i in range(10)]
    p += [text(677,116,'10 logits',12.7),path('M371 81 V105 H271 V112',stroke=GRAY,dash='3 3'),
          text(10,318,'Stages 1–3: Conv1D → BN → GELU. Stage 4: affine Conv1D.',12,'start')]
    write(file,720,330,'HStem overview with a hierarchical backbone and a local-stage expansion',
          'The larger lower panel emphasizes progressive token formation. Tensor geometry is schematic; dimension labels are exact.',
          [('Global signal and readout',p),('HStem feature tensors',backbone()),('Local overlapping convolution',stage_detail())])

def architecture_vertical(file):
    p=heading(10,16,'(a) Vertical identification network',282)
    items=[('10 TX logits',PINK),('Linear TX head',PJ),('Final LN + mean pool',NM),('Four-head MHA block 2',AT),('Four-head MHA block 1',AT),
           ('Linear + position + input LN',PJ),('Stage 4 · 32 × 64 (affine)',PJ),('Stage 3 · 128 × 64',HS),('Stage 2 · 512 × 64',HS),('Stage 1 · 2,048 × 48',HS),('Shared CNN · 8,192 × 32',RF),('Five RF views · 8,192 × 5',RF)]
    for i,(name,color) in enumerate(items):
        y=34+i*30;p += block(18,y,248,22,name,color,size=12)
        if i:p += [line(142,y,142,y-7,True)]
    p += [rect(11,210,262,122,'none',GREEN,.9),rect(11,119,262,60,'none',ORANGE,.9)]
    # A larger, spatially explicit local aggregation panel to the right.
    detail=stage_detail(0,0)
    import re
    detail=[re.sub(r'font-size="([0-9.]+)"',lambda m:f'font-size="{float(m[1])/1.65:.4f}"',v.replace('(c) Local stage','(b) Local stage')) for v in detail]
    p += [group(detail,365,37,1.65),text(500,362,'Stages 1–3 apply BN and GELU.',12),
          text(500,382,'Stage 4 is affine (k = s = 4, p = 0).',12),text(500,402,'Repeated MHA blocks have distinct weights.',11),
          text(143,412,'RMS → FFT → TrueIB → IFFT → views',11)]
    write(file,720,426,'Vertical HStem overview with enlarged local aggregation','Alternative B: vertical main computation and an expanded local stage.',[('Main computation and local expansion',p)])

def dependency_rows(stages,token):
    lo=hi=token;rows=[(lo,hi)]
    for s in reversed(stages):lo,hi=s['stride']*lo-s['padding'],s['stride']*hi-s['padding']+s['kernel']-1;rows.append((lo,hi))
    return rows

def matched(file,data,alternative=False):
    stages=data['method_geometry']['hierarchical_stages'];rows=dependency_rows(stages,1)
    assert rows==[(1,1),(4,7),(14,33),(54,137),(214,553)]
    p=heading(10,15,'(a) Direct long projection',207)+heading(233,15,'(b) Progressive local aggregation',710)
    p += block(15,35,183,23,'32 tokens · 64 channels',RF)+block(247,35,187,23,'32 tokens · 64 channels',RF)
    p += block(15,80,183,34,'Pointwise channel mixing',PJ,'64 → 64, k = 1')
    p += [line(106.5,80,106.5,60,True),rect(15,134,183,54,PJ),text(106.5,149,'Grouped Conv1D · 8 groups',13.5),
          text(106.5,164,'k = 340, s = 256, p = 42',11),mathsvg(106.5,171,r'\mathbf{z}_{\rm LP}=W_{\rm LP}\mathbf{u}+\mathbf{b}_{\rm LP}',11),line(106.5,134,106.5,116,True)]
    for i in range(4):
        yy=164-32*i
        p += block(247,yy,187,24,f'Stage {i+1}: Conv1D–BN–GELU' if i<3 else 'Stage 4: Affine Conv1D',HS if i<3 else PJ,size=11.5)
        p += [line(340.5,yy,340.5,yy-6,True)]
    p += block(15,205,695,23,'Shared RF features H₀ · 8,192 × 32',RF)
    p += [path('M220 205 V198 H106.5 V190',arrow=True),path('M220 198 H340.5 V190',arrow=True)]
    # True dependency intervals, on the original feature-grid coordinate system.
    x=lambda v:535+(v-208)/351*145
    coords=[(0,214,553,0,1,11),(1,54,137,1.5,4,18),(2,14,33,7.5,16,46),(3,4,7,31.5,64,158),(4,1,1,127.5,256,350)]
    for level,lo,hi,c,j,r in coords:
        yy=190-32*level
        p += [line(x(c+lo*j),yy,x(c+hi*j),yy,stroke=GREEN,sw=1),text(530,yy+4,f'H{level} [{lo}' + (f':{hi}]' if lo!=hi else ']'),12,'end'),text(711,yy-5,f'R={r}',12,'end')]
        indices=range(lo,hi+1) if hi-lo<20 else sorted({lo,hi,*range(lo,hi+1,math.ceil((hi-lo+1)/12))})
        p += [circle(x(c+k*j),yy,1.9,'white',GREEN) for k in indices]
    for lev in range(1,5):
        c=coords[lev];prev=coords[lev-1];parent=c[1];kernel=4 if lev==4 else 8;pad=0 if lev==4 else 2
        for k in range(4*parent-pad,4*parent-pad+kernel):p.append(line(x(prev[3]+k*prev[4]),190-32*(lev-1)-2,x(c[3]+parent*c[4]),190-32*lev+2,stroke=GREEN,sw=.85))
    p += [text(108,246,'94.500% · 138,346 parameters',13.2),text(434,246,'97.335% · 133,690 parameters',13.2,color=BLUE,weight='bold'),
          text(692,246,'+2.835 pp',13.8,'end',color=BLUE,weight='bold'),text(585,261,'Selected valid fan-ins; other paths omitted.',11.5)]
    p += heading(10,278,'(c) Matched nominal convolution-path support',710)
    xx=lambda v:80+(v+64)*.81
    for token,yy,color in [(0,299,HS),(1,321,RF)]:
        lo=256*token-47
        p += [text(60,yy+9,f'Token {token}',11,'end'),rect(xx(lo-.5),yy,350*.81,12,color,INK,.7),line(xx(127.5+256*token),yy-2,xx(127.5+256*token),yy+15)]
        if token==0:p += [rect(xx(-47.5),yy,47*.81,12,'url(#padding)',INK,.5)]
        p += [rect(xx(208.5),yy,94*.81,12,'none',ORANGE,1.2)]
    p += [line(xx(-.5),294,xx(-.5),343,stroke=GRAY,sw=.6,dash='3 2'),text(xx(255.5),294,'94 shared positions',11,color=ORANGE)]
    for v in (-47,0,127.5,209,302,383.5,558):p.append(text(xx(v),349,f'{v:g}'.replace('-','−'),12))
    p += [text(678,308,'Support 350',11,'end'),text(678,330,'Stride 256',11,'end'),
          text(360,370,'BN frozen; five-view coordinates. First center 127.5. Hatching marks padding.',12)]
    write(file,720,379,'Direct versus hierarchical RF token formation at matched support',
          'Both tokenizers compute upward from the same input. Geometric supports are inclusive; they are not physical end-to-end IQ supports.',[('Matched operators, true local paths and support geometry',p)])

def generate(folder,alternative=False):
    from frozen_figure_inputs import read_plot_inputs as read_inputs
    from figure_policy import can_generate
    data,_=read_inputs();folder.mkdir(parents=True,exist_ok=True)
    for stem,fn in [('cross_receiver_system',system),('identification_pipeline',architecture),('matched_tokenizers',matched)]:
        if folder.name=='figures' and not can_generate(stem):continue
        if stem=='cross_receiver_system':fn(folder/(stem+'.svg'),alternative)
        else:fn(folder/(stem+'.svg'),data,alternative)
