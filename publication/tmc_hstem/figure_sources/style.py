"""Physical-size vector style shared by all newly designed manuscript figures."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,Arc
import numpy as np
PAPER=Path(__file__).resolve().parents[1]
BLUE='#173F63'; GRAY='#7C909F'; ORANGE='#B96832'; INK='#17212A'; PALE='#E9F0F4'; LIGHT='#F1F3F4'
plt.rcParams.update({'font.family':'Arial','font.size':8.4,'axes.labelsize':8.4,'axes.titlesize':8.8,
 'axes.titleweight':'bold','legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.65,'lines.linewidth':1.05,'savefig.facecolor':'white','figure.facecolor':'white',
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'hatch.linewidth':.45})
def rows(name):
 with (PAPER/'data'/name).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def canvas(width,height,xmax=100,ymax=40):
 fig=plt.figure(figsize=(width,height));ax=fig.add_axes([.01,.01,.98,.98]);ax.set(xlim=(0,xmax),ylim=(0,ymax));ax.axis('off');return fig,ax
def text(ax,x,y,s,**kw):
 defaults=dict(ha='center',va='center',fontsize=8.4,color=INK);defaults.update(kw);return ax.text(x,y,s,**defaults)
def box(ax,x,y,w,h,label='',fc='white',ec=GRAY,lw=.7,**kw):
 ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=lw,zorder=2))
 if label:text(ax,x+w/2,y+h/2,label,**kw)
def arrow(ax,x,y,xx,yy,color=INK,style='-',lw=.85):
 ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=7,linewidth=lw,color=color,linestyle=style,shrinkA=2,shrinkB=2,zorder=4))
def grid(ax,x,y,w,h,cols=9,rr=5,fc=PALE,edge=GRAY,highlight=0):
 box(ax,x,y,w,h,fc=fc,ec=edge)
 for i in range(1,cols):ax.plot([x+w*i/cols]*2,[y,y+h],color='white',lw=.65,zorder=3)
 for i in range(1,rr):ax.plot([x,x+w],[y+h*i/rr]*2,color='white',lw=.65,zorder=3)
 if highlight:ax.add_patch(Rectangle((x,y),w*highlight/cols,h,facecolor='none',edgecolor=ORANGE,lw=1,zorder=5))
def save(fig,name,width=None):
 for ext in ('pdf','svg','png'):
  dest=PAPER/('figure_sources' if ext=='svg' else ('review/previews' if ext=='png' else 'figures'))/(name+'.'+ext)
  dest.parent.mkdir(parents=True,exist_ok=True);fig.savefig(dest,dpi=240,metadata={'Creator':'Matplotlib; original vector drawing from frozen HStem inputs'} if ext=='pdf' else None)
 plt.close(fig)
def panel(ax,label,title):ax.set_title(f'({label}) {title}',loc='left',pad=5)
def tidy(ax,axis='y'):ax.grid(axis=axis,color='#DDE2E5',lw=.45,zorder=0);ax.set_axisbelow(True)
