"""Hand-composed SVG plates: no graph/layout engine and no model execution.

All coordinates are deliberate print-layout choices. SVG text remains editable;
STIX math glyphs are exported as paths. Inkscape produces the vector PDFs.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse
import io
import json
import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib import mathtext, rc_context
from matplotlib.font_manager import FontProperties


HERE = Path(__file__).resolve().parent
OUT = HERE/'output/reconstruction'
INK='#202326'; GRAY='#55575a'; RULE='#aeb3b8'
RF='#C1D9EC'; HS='#C9DFBA'; AT='#F5CCA2'
NORM='#F5E5A7'; PROJ='#DAD1EB'; PRED='#F1C9CE'
BLUE='#2879B9'; GREEN='#527b34'; ORANGE='#a45c22'
math_id=0

def text(x,y,s,size=12,anchor='middle',color=INK,weight='normal'):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')

def rect(x,y,w,h,fill='white',stroke=INK,sw=.85,dash=''):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash}"/>')

def path(d,stroke=INK,sw=1,fill='none',arrow=False,dash=''):
    return (f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}" '
            f'stroke-dasharray="{dash}"'+(' marker-end="url(#arrow)"' if arrow else '')+'/>' )

def line(x,y,xx,yy,arrow=False,stroke=INK,sw=1,dash=''):
    return path(f'M{x} {y} L{xx} {yy}',stroke,sw,arrow=arrow,dash=dash)

def circle(x,y,r=2,fill='white',stroke=INK):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width=".8"/>'

def group(p,x=0,y=0,s=1):
    return f'<g transform="translate({x} {y}) scale({s})">'+''.join(p)+'</g>'

def mathsvg(x,y,expression,size=12):
    """Centered STIX math, with y at its upper edge; native vector paths."""
    global math_id
    math_id+=1
    stream=io.BytesIO()
    with rc_context({'mathtext.fontset':'stix','svg.fonttype':'path'}):
        mathtext.math_to_image('$'+expression+'$',stream,format='svg',dpi=72,
                              prop=FontProperties(size=size),color=INK)
    root=ET.fromstring(stream.getvalue())
    for parent in root.iter():
        for child in list(parent):
            if child.attrib.get('id')=='patch_1': parent.remove(child)
    w,h=map(float,root.attrib['viewBox'].split()[2:])
    inner=''.join(ET.tostring(e,encoding='unicode') for e in root)
    ids=re.findall(r'id="([^"]+)"',inner)
    for old in sorted(set(ids),key=len,reverse=True):
        new=f'm{math_id}_{old}'
        inner=inner.replace(f'id="{old}"',f'id="{new}"').replace(f'#{old}"',f'#{new}"').replace(f'#{old})',f'#{new})')
    return f'<g data-math="true" transform="translate({x-w/2:.3f} {y})">{inner}</g>'

def block(x,y,w,h,label,fill,sub=None,size=12):
    p=[rect(x,y,w,h,fill)]
    if sub:
        p += [text(x+w/2,y+h/2-2,label,size),text(x+w/2,y+h/2+11,sub,11)]
    else: p.append(text(x+w/2,y+h/2+4,label,size))
    return p

def title(x,y,label,right):
    return [text(x,y,label,13,'start'),line(x,y+6,right,y+6,stroke=RULE,sw=.65)]

def write(file,height,title_,description,layers):
    file.parent.mkdir(parents=True,exist_ok=True)
    body=[]
    for i,(name,p) in enumerate(layers):
        body.append(f'<g id="layer-{i}" inkscape:groupmode="layer" inkscape:label="{escape(name)}">'+''.join(p)+'</g>')
    file.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
      width="7.10in" height="{7.1*height/720:.7f}in" viewBox="0 0 720 {height}"
      font-family="Times New Roman" stroke-linecap="round" stroke-linejoin="round" role="img">
      <title>{escape(title_)}</title><desc>{escape(description)}</desc>
      <defs><marker id="arrow" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L6 3 L0 6 Z" fill="{INK}"/></marker>
      <pattern id="padding" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 1 L1 -1 M0 6 L6 0 M5 7 L7 5" stroke="{GRAY}" stroke-width=".6"/></pattern></defs>
      <rect width="720" height="{height}" fill="white"/>
      {''.join(body)}</svg>''',encoding='utf-8',newline='\n')

def trace(v,x,y,w,h,color=BLUE):
    v=np.asarray(v); v=v/max(np.max(np.abs(v)),1e-8)
    pts=' '.join(f'{xx:.2f},{y-h*vv:.2f}' for xx,vv in zip(np.linspace(x,x+w,len(v)),v))
    return [line(x,y,x+w,y,stroke=RULE,sw=.45),f'<polyline points="{pts}" stroke="{color}" stroke-width=".8" fill="none"/>']

def rf_representation():
    """Schematic analytic signal; transformations equal the manuscript equations."""
    n=np.arange(8192); q=n%1024
    z=np.exp(2j*np.pi*(-q/16+q*q/(16*1024)))
    z=z/np.sqrt(np.mean(np.abs(z)**2)+1e-6)
    freq=np.fft.fftfreq(len(n),1e-6)
    mask=np.abs(freq)<=62500
    ib=np.fft.ifft(np.fft.fft(z)*mask)
    g=np.log1p(np.abs(np.fft.fftshift(np.fft.fft(ib))))
    spec=(g-g.mean())/g.std(ddof=1)
    p=title(10,16,'(a) RF representation',205)
    p += [text(108,37,'Analytic LoRa signal (schematic)',11,color=GRAY)]
    p += trace(z.real[320:600:2],37,62,147,8)
    p += trace(z.imag[320:600:2],37,84,147,8,ORANGE)
    p += [text(27,65,'I',11),text(27,87,'Q',11),text(108,107,'Aligned IQ · 8,192 samples',12)]
    p += [line(108,115,108,127,True)]+block(47,130,122,23,'RMS normalization',RF)
    p += [line(108,153,108,166,True)]+block(66,169,84,23,'FFT',RF)
    p += [line(108,192,108,205,True)]+block(37,208,142,31,'TrueIB mask',RF,'|f| ≤ 62.5 kHz')
    p += [line(24,169,24,282,stroke=BLUE,sw=.9),line(24,169,32,169,stroke=BLUE,sw=.9),
          line(24,282,32,282,stroke=BLUE,sw=.9),text(17,229,'',11)]
    p += [line(108,239,108,251,True)]+block(66,254,84,23,'IFFT',RF)
    p += [text(108,301,'Reconstructed in-band IQ',12),line(108,281,108,288,True),
          line(108,308,108,318,True)]
    for y,v,label,c in [(337,ib.real,'I[n]',BLUE),(358,ib.imag,'Q[n]',ORANGE),
                         (379,np.log1p(np.sqrt(abs(ib)**2+1e-6)),'A[n]',GREEN),
                         (400,np.angle(ib)/np.pi,'φ[n]',GRAY)]:
        p += trace(v[320:600:2],52,y,132,6,c)+[text(46,y+4,label,11,'end')]
    p += [text(120,419,'Time-sample index n',11,color=GRAY)]
    p += trace(spec[::16],52,440,132,10)
    p += [text(46,444,'S[k*]',11,'end'),text(120,464,'Shifted frequency-bin index k*',11,color=GRAY),
          text(108,488,'Five views · 8,192 × 5',12)]
    return p

def stage_detail():
    p=title(481,16,'(c) Local HStem stage',710)
    p += [text(594,40,'Stages 1–3: overlapping neighborhoods',11)]
    # Two windows of 8 taps displaced by four positions.
    for i in range(12): p.append(rect(499+16*i,202,13,13,'white',RULE,.6))
    p += [rect(497,199,126,19,'none',GREEN,1.2),rect(561,196,126,25,'none',BLUE,1),
          text(593,238,'k = 8, stride = 4, padding = 2',11)]
    p += [path('M510 198 L561 171 M609 198 L624 171',sw=.75),
          path('M577 195 L561 171 M674 195 L624 171',stroke=BLUE,sw=.65)]
    p += block(549,148,89,23,'Conv1D',HS)
    p += [line(593.5,148,593.5,138,True)]+block(549,112,89,23,'BN',NORM)
    p += [line(593.5,112,593.5,102,True)]+block(549,76,89,23,'GELU',HS)
    p += [line(593.5,76,593.5,62,True),text(593,57,'Output features',12)]
    p += [text(594,257,'Stage 4: affine Conv1D only (k = s = 4)',11)]
    return p

def attention_detail():
    p=title(481,281,'(d) One four-head MHA block',710)
    # All arrows are upward, including the external identity residual.
    p += block(554,301,82,21,'LN',NORM)
    p += [circle(595,342,7),text(595,346,'+',13),line(595,335,595,324,True)]
    p += block(536,359,118,22,'Output projection',PROJ)
    p += [line(595,359,595,350,True)]
    p += block(554,394,82,22,'Concat',AT)+[line(595,394,595,383,True)]
    # A repeated-head symbol, not four fictitious serial operations.
    for offset in (9,6,3): p += [rect(520+offset,430-offset,149,47,AT,INK,.65)]
    p += [rect(520,430,149,47,AT),text(594.5,446,'Scaled dot-product',11.5)]
    p += [line(595,430,595,418,True),text(684,449,'×4',11,'start')]
    p += [mathsvg(595,453,r'\operatorname{softmax}(QK^\top/4)V',11)]
    for x,label in [(518,'Q'),(576,'K'),(634,'V')]:
        p += block(x,488,40,21,label,PROJ)
        p += [line(x+20,488,x+20,478,True)]
    p += [path('M595 533 V520 H538 V511',arrow=True),
          path('M595 520 V511',arrow=True),path('M595 520 H654 V511',arrow=True),
          path('M595 525 H700 V342 H604',arrow=True),
          text(688,389,'Identity',11,'end'),text(595,547,'Input U · 32 × 64',12),
          text(595,564,'32 × 16 per head; independent block weights',10.5,color=GRAY)]
    return p

def main_vertical():
    p=title(230,16,'(b) HStem network',460)
    x=254;w=178;c=x+w/2
    # Input and CNN at the bottom.
    p += block(x,531,w,25,'Five RF views · 8,192 × 5',RF)
    p += [line(c,531,c,520,True)]
    p += block(x,481,w,36,'Shared CNN · 8,192 × 32',RF,'k = 7, 5 · BN + LeakyReLU')
    p += [line(c,481,c,446,True)]
    # The independent tokenizer frame surrounds only the four HStem stages.
    p += [rect(239,291,208,167,'none',GREEN,.9),text(246,307,'HStem tokenizer',11.5,'start',color=GREEN)]
    stages=[(417,'Stage 1 · 2,048 × 48',True),(381,'Stage 2 · 512 × 64',True),
            (345,'Stage 3 · 128 × 64',True),(313,'Stage 4 · 32 × 64',False)]
    for y,label,nonlinear in stages:
        p += block(x,y,w,28,label,HS if nonlinear else PROJ,sub=None)
        if nonlinear:
            # Small semantic operator strip; avoids adding a fourth nonlinear stage.
            p += [rect(x,y+23,w*.54,5,HS,INK,.35),rect(x+w*.54,y+23,w*.18,5,NORM,INK,.35),rect(x+w*.72,y+23,w*.28,5,HS,INK,.35)]
    for low,hi in [(417,409),(381,373),(345,341)]: p += [line(c,low,c,hi,True)]
    p += [text(c,281,'32 × 64 RF tokens',12),line(c,313,c,287,True),line(c,268,c,261,True)]
    p += block(x,225,w,36,'Input projection + position',PROJ,'+ input LN')
    p += [rect(x,253,w,8,NORM,INK,.4)]
    p += [line(c,225,c,214,True),rect(239,123,208,90,'none',ORANGE,.9)]
    p += block(x,181,w,23,'Four-head MHA block 1',AT)
    p += [line(c,181,c,173,True)]+block(x,148,w,23,'Four-head MHA block 2',AT)
    p += [line(c,148,c,118,True)]+block(x,88,w,27,'Final LN + mean pooling',NORM)
    p += [line(c,88,c,77,True)]+block(x,52,w,23,'Linear TX head',PROJ)
    p += [line(c,52,c,44,True)]+block(x,24,w,18,'10 TX logits',PRED)
    # Dashed callouts terminate at panel boundaries and never denote computation.
    p += [path('M448 365 H465 V156 H478',stroke=GRAY,sw=.7,dash='3 3'),
          path('M448 161 H469 V295 H478',stroke=GRAY,sw=.7,dash='3 3')]
    return p

def legend(y):
    p=[]
    for x,label,color in [(12,'RF front-end',RF),(135,'HStem',HS),(242,'Attention',AT),
                          (356,'BN / LN',NORM),(463,'Projection',PROJ),(593,'Prediction',PRED)]:
        p += [rect(x,y-9,12,10,color,INK,.5),text(x+18,y,label,11,'start')]
    return p

def figure2(file,variant='A'):
    if variant=='A':
        # Align the compact left representation with the main network input.
        p=rf_representation()
        p += [path('M108 496 V543 H251',arrow=True),text(108,526,'F (positions × channels)',11)]
        write(file,596,'HStem: from RF views to transmitter logits',
              'Bottom-up main network; three nonlinear HStem stages and one affine stage; two independent residual MHA blocks. Analytic signals are schematic.',
              [('RF representation',p),('Main network',main_vertical()),
               ('Local stage',stage_detail()),('Four-head attention',attention_detail()),('Functional legend',legend(588))])
    else:
        # CvT alternative: a single left-to-right global band, with two vertical
        # enlarged modules below. This is deliberately a different composition.
        p=title(10,16,'(a) Global RF identification architecture',710)
        xs=[10,131,253,375,497,619]
        labels=[('Five RF views',RF,'8,192 × 5'),('Shared CNN',RF,'8,192 × 32'),
                ('HStem',HS,'32 × 64 tokens'),('Input + position',PROJ,'+ LN'),
                ('MHA ×2',AT,'independent weights'),('LN + pool',NORM,'Linear → 10 logits')]
        for x,(a,c,b) in zip(xs,labels):
            p += block(x,47,91,49,a,c,b,11.5)
            if x<619:p += [line(x+92,72,x+118,72,True)]
        p += [text(360,119,'Aligned IQ → RMS → FFT → TrueIB mask → IFFT → five views (schematic)',12),
              text(360,139,'I, Q, A, φ: sample index n; S: shifted frequency-bin index k*',11)]
        hs=title(10,174,'(b) Four-stage HStem expansion',345)
        hs += [rect(30,199,294,258,'none',GREEN,.85)]
        for y,label,sub,c in [(403,'Stage 1','8,192 × 32 → 2,048 × 48',HS),
                             (344,'Stage 2','2,048 × 48 → 512 × 64',HS),
                             (285,'Stage 3','512 × 64 → 128 × 64',HS),
                             (226,'Stage 4 · affine Conv1D','128 × 64 → 32 × 64',PROJ)]:
            hs += block(51,y,252,40,label,c,sub)
            if y>226:hs += [line(177,y,177,y-17,True)]
        hs += [text(177,481,'Stages 1–3: Conv1D → BN → GELU',12),
               text(177,501,'k = 8, s = 4, p = 2; stage 4: k = s = 4',11),
               text(177,524,'Overlapping neighborhoods are aggregated before decimation.',11)]
        # Existing detail is manually repositioned at full scale.
        att=group([part.replace('(d) One four-head','(c) One four-head') for part in attention_detail()],-110,-109)
        write(file,563,'CvT-style overview with a vertical HStem expansion',
              'One horizontal global network and vertical tokenizer and attention detail.',
              [('Global flow',p),('Vertical HStem',hs),('MHA expansion',[att]),('Functional legend',legend(551))])

def comparison(x=10,y=0,wide=False):
    """Shared input, equal output interfaces, upward comparison in both paths."""
    centers=[92,270] if not wide else [174,542]
    width=152 if not wide else 260
    p=title(x,16+y,'(a) Matched token formation',356 if not wide else 710)
    c1,c2=centers
    for c,name,color in [(c1,'Long-Patch',BLUE),(c2,'HStem',GREEN)]:
        p += [text(c,40+y,name,13,color=color)]
        p += block(c-width/2,49+y,width,22,'32 × 64 tokens',RF)
    # Long-Patch has two affine operations; spacing makes the direct route clear.
    p += block(c1-width/2,107+y,width,35,'Pointwise mix · k = 1',PROJ,'64 → 64 · affine mapping')
    p += [line(c1,107+y,c1,73+y,True)]
    p += [rect(c1-width/2,183+y,width,52,PROJ),text(c1,198+y,'Grouped Conv1D',12),
          text(c1,213+y,'8 groups · k = 340 · s = 256',11),
          text(c1,228+y,'p = 42 · 32 → 64 channels',11),line(c1,183+y,c1,144+y,True)]
    # HStem resolves all four levels instead of a symbolic dependency tree.
    for yy,label,sub,fill in [(209,'Stage 1','Conv1D + BN + GELU',HS),
                              (165,'Stage 2','Conv1D + BN + GELU',HS),
                              (121,'Stage 3','Conv1D + BN + GELU',HS),
                              (77,'Stage 4','Affine Conv1D',PROJ)]:
        p += block(c2-width/2,yy+y,width,34,label,fill,sub)
        p += [line(c2,yy+y,c2,yy-8+y,True)]
    # The input strip joins before branching; it is truly shared.
    p += block(28 if not wide else 38,265+y,310 if not wide else 644,24,
               'Shared CNN features h₀ · 8,192 × 32',RF)
    p += [path(f'M183 {265+y} V253 H{c1} V237',arrow=True) if not wide else
          path(f'M360 {265+y} V253 H{c1} V237',arrow=True)]
    p += [path(f'M{183 if not wide else 360} {253+y} H{c2} V245',arrow=True)]
    p += [text(c1,311+y,'94.500% · 138,346 parameters',12,color=BLUE),
          text(c2,311+y,'97.335% · 133,690 parameters',12,color=GREEN),
          text((c1+c2)/2,330+y,'Matched GPU evaluation · full-model parameter counts',11,color=GRAY)]
    return p

def local_support(x=382,y=0,width=328):
    p=title(x,16+y,'(b) Local convolution paths',x+width)
    p += [text(x+width/2,40+y,'Interior token 1 · one valid fan-in per level',11)]
    # Row labels contain full participating index intervals. Geometry is in
    # five-view coordinates, so each fan follows real kernel taps only.
    rows=[(0,214,553,0,1,11),(1,54,137,1.5,4,18),
          (2,14,33,7.5,16,46),(3,4,7,31.5,64,158),(4,1,1,127.5,256,350)]
    left=x+78;right=x+width-55
    xx=lambda v:left+(v-208)/351*(right-left)
    yy=lambda level:245+y-43*level
    for level,lo,hi,center,jump,r in rows:
        yp=yy(level)
        p += [line(xx(center+lo*jump),yp,xx(center+hi*jump),yp,stroke=GREEN,sw=1.1),
              text(x+1,yp-5,f'h{level} [{lo}' + (f':{hi}]' if lo!=hi else ']'),10.5,'start'),
              text(x+width,yp+4,f'R = {r}',11,'end')]
        count=hi-lo+1
        indices=range(lo,hi+1) if count<22 else sorted({lo,hi,*range(lo,hi+1,math.ceil(count/15))})
        p += [circle(xx(center+i*jump),yp,1.5 if count>22 else 2.1,'white',GREEN) for i in indices]
    for lev in range(1,5):
        row=rows[lev]; prev=rows[lev-1]
        parent=row[1]; k=4 if lev==4 else 8;s=4;pad=0 if lev==4 else 2
        indices=range(s*parent-pad,s*parent-pad+k)
        xp=xx(row[3]+parent*row[4])
        for i in indices:
            p += [line(xx(prev[3]+i*prev[4]),yy(lev-1)-2,xp,yy(lev)+3,stroke=GREEN,sw=.55)]
    p += [text(x+width/2,270+y,'Rows show full index intervals; other paths omitted.',11,color=GRAY),
          text(x+width/2,289+y,'Nominal convolution support with BN frozen.',11,color=GRAY)]
    return p

def geometry(x=10,y=352,width=700,compact=False):
    p=title(x,16+y,'(c) Shared support, overlap and boundary padding',x+width)
    # Cells represent inclusive integer indices: a 350-coordinate interval has
    # continuous drawn boundaries at index - .5 and last index + .5.
    span=width-145; left=x+61
    scale=span/650
    xx=lambda v:left+(v+64)*scale
    for j in (0,1):
        first=256*j-47;last=256*j+302;cy=42+y+22*j
        p += [text(x+45,cy+9,f'Token {j}',11,'end'),
              rect(xx(first-.5),cy,350*scale,13,HS if j==0 else RF),
              line(xx(127.5+256*j),cy-2,xx(127.5+256*j),cy+15)]
        if j==0:p += [rect(xx(-47.5),cy,47*scale,13,'url(#padding)',INK,.5)]
    p += [line(xx(-.5),y+36,xx(-.5),y+88,stroke=GRAY,sw=.7,dash='3 2'),
          rect(xx(208.5),y+42,94*scale,13,'none',ORANGE,1.5),
          rect(xx(208.5),y+64,94*scale,13,'none',ORANGE,1.5),
          text(xx(255.5),y+34,'94 shared positions',11,color=ORANGE)]
    for value in (-47,0,127.5,209,302,383.5,558):
        p += [text(xx(value),y+95,f'{value:g}',10.5)]
    p += [line(xx(127.5),y+108,xx(383.5),y+108,sw=.75),
          line(xx(127.5),y+104,xx(127.5),y+112,sw=.75),
          line(xx(383.5),y+104,xx(383.5),y+112,sw=.75),
          text(xx(255.5),y+123,'Jump = 256',11),
          text(x+width,y+55,'R = 350',12,'end'),text(x+width,y+76,'Hatched: padding',11,'end'),
          text(x+width/2,y+144,'Five-view coordinates; the complete IQ dependency also includes global transforms and attention.',11,color=GRAY)]
    return p

def figure3(file,variant='A'):
    if variant=='A':
        jac=[mathsvg(545,307,r'J_H(h_0)\ \mathrm{depends\ on}\ h_0',12),
             text(545,330,'GELU slopes vary with the input.',11,color=GRAY)]
        write(file,507,'Long-Patch and HStem at matched convolution support',
              'Both tokenizers have a shared input and upward computation to equal output shapes. Local branches are actual convolution taps, with full participating index intervals. Geometry and metrics are frozen.',
              [('Two tokenizers',comparison()),('Convolution paths',local_support()),
               ('Jacobian annotation',jac),('Support geometry',geometry(y=352))])
    else:
        # A wide comparison first, followed by the two analyses as stacked strips.
        # All calculations still run bottom-up.
        p=comparison(wide=True)
        ls=group(local_support(10,0,328),0,349)
        gg=title(380,365,'(c) Shared support geometry',710)
        xx=lambda v:418+(v+64)*.43
        for j in (0,1):
            yy=403+36*j
            gg += [text(406,yy+10,str(j),11,'end'),rect(xx(256*j-47.5),yy,350*.43,15,HS if j==0 else RF),
                   line(xx(127.5+256*j),yy-4,xx(127.5+256*j),yy+19)]
            if j==0:gg += [rect(xx(-47.5),yy,47*.43,15,'url(#padding)',INK,.5)]
        gg += [rect(xx(208.5),403,94*.43,15,'none',ORANGE,1.4),
               rect(xx(208.5),439,94*.43,15,'none',ORANGE,1.4),
               text(545,486,'R = 350 · jump = 256 · overlap = 94',12),
               text(545,510,'First center = 127.5; hatching: padding',11),
               text(545,540,'Five-view coordinates, with BN frozen.',11,color=GRAY),
               text(545,562,'Global transforms and attention also',11,color=GRAY),
               text(545,577,'contribute to the full IQ dependency.',11,color=GRAY),
               mathsvg(545,606,r'J_H(h_0)\ \mathrm{depends\ on}\ h_0',12)]
        write(file,655,'Wide paired architectures with path and geometry panels below',
              'Alternative composition with a wide paired model comparison and separate local-path and support strips.',
              [('Paired vertical architectures',p),('Local path strip',[ls]),('Support geometry',gg)])

def export(svg):
    inkscape=shutil.which('inkscape.com') or shutil.which('inkscape') or 'C:/Program Files/Inkscape/bin/inkscape.com'
    subprocess.run([inkscape,str(svg),'--export-type=pdf',
                    f'--export-filename={svg.with_suffix(".pdf")}'],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    subprocess.run(['pdftoppm','-singlefile','-png','-r','160',str(svg.with_suffix('.pdf')),
                    str(svg.with_suffix(''))],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)

def compact_plate(svg,factor):
    """Reduce the deliberately generous draft gaps, preserving text/math size.

    Horizontal dimensions and font sizes stay fixed at their print values.
    This is a fixed design transform, not an automatic graph layout.
    """
    ns='http://www.w3.org/2000/svg'
    ET.register_namespace('',ns)
    ET.register_namespace('inkscape','http://www.inkscape.org/namespaces/inkscape')
    root=ET.parse(svg).getroot()
    width,height=map(float,root.attrib['viewBox'].split()[2:])
    root.set('viewBox',f'0 0 {width:g} {height*factor:g}')
    root.set('height',f'{7.1*height*factor/720:.7f}in')
    for el in list(root):
        if el.tag==f'{{{ns}}}rect' and el.get('width')=='720':
            el.set('height',f'{height*factor:g}')
        if el.tag!=f'{{{ns}}}g':continue
        prior=el.get('transform','')
        el.set('transform',f'scale(1 {factor}) {prior}')
        for obj in el.iter():
            if obj.tag==f'{{{ns}}}text':
                y=float(obj.get('y','0'))
                obj.set('transform',f'translate(0 {y}) scale(1 {1/factor}) translate(0 {-y}) '+obj.get('transform',''))
            elif obj.get('data-math')=='true':
                obj.set('transform',obj.get('transform','')+f' scale(1 {1/factor})')
    ET.ElementTree(root).write(svg,encoding='utf-8',xml_declaration=True)

def render_architecture(file,variant='A'):
    figure2(file,variant)
    if variant=='A':compact_plate(file,.76)

def render_matched(file,variant='A'):
    figure3(file,variant)
    if variant=='A':compact_plate(file,.76)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install',action='store_true')
    args=parser.parse_args()
    data=json.loads((HERE/'SCHEMATIC_EVIDENCE.json').read_text(encoding='utf-8'))
    stages=data['method_geometry']['hierarchical_stages']
    assert [s['local_support'] for s in stages]==[18,46,158,350]
    assert [(s['kernel'],s['stride'],s['padding']) for s in stages]==[(8,4,2)]*3+[(4,4,0)]
    counts={r['arm']:r['params'] for r in data['method_geometry']['accounting']}
    assert (counts['H0'],counts['LP'])==(133690,138346)
    accuracies={r['arm']:round(r['accuracy_pct'],3) for r in data['structure']['summary']}
    assert (accuracies['H0'],accuracies['LP'])==(97.335,94.5)
    folder=OUT/'options'
    for stem,fn in [('fig2',render_architecture),('fig3',render_matched)]:
        for variant in ('A','B'):
            svg=folder/f'{stem}_{variant}.svg'
            fn(svg,variant)
            export(svg)
            print(svg.name,flush=True)
    if args.install:
        for source,target in [('fig2_A','identification_pipeline'),('fig3_A','matched_tokenizers')]:
            for ext in ('svg','pdf'):
                shutil.copy2(folder/f'{source}.{ext}',HERE/'figures'/f'{target}.{ext}')

if __name__=='__main__':main()
