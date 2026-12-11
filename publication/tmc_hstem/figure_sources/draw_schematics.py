"""Original editable vector system, tensor architecture and computation diagrams."""
from style import *

def radio(ax,x,y,label,source=True):
 box(ax,x,y,11,4.3,fc=PALE if source else '#F6EADF',ec=BLUE if source else ORANGE)
 for q in range(3):box(ax,x+1.5+q*2.5,y+1.1,1.2,1.8,fc=BLUE if source else ORANGE,ec='none')
 ax.plot([x+8,x+8],[y+4.3,y+7],color=INK,lw=.9)
 for size in (2.0,3.4):ax.add_patch(Arc((x+8,y+7),size,size,theta1=25,theta2=155,lw=.65,color=INK))
 text(ax,x+5.5,y-2.4,label,fontsize=8)

def system():
 fig,ax=canvas(3.5,2.65,100,70)
 text(ax,49,67,'Enrolled wireless devices',weight='bold')
 for i,x in enumerate([9,40,71]):
  box(ax,x,54,12,7,fc='white',ec=GRAY)
  box(ax,x+3,56,5,3,fc=PALE,ec=GRAY,lw=.5)
  text(ax,x+6,50,['TX 1','TX k','TX K'][i],fontsize=8)
  ax.plot([x+10,x+10],[61,64],color=GRAY,lw=.7)
 text(ax,48,45.5,'Wireless observations: same enrolled TX set',fontsize=7.5)
 ax.plot([12,83],[42,42],color=GRAY,lw=.65,linestyle=(0,(2,2)))
 for x in (15,42,81):arrow(ax,x,42,x,39,color=GRAY)
 radio(ax,7,31,'Source RX 1');radio(ax,34,31,'Source RX m')
 radio(ax,73,31,'Held-out RX',False)
 ax.plot([62,62],[6,42],color=GRAY,lw=.65,linestyle=(0,(3,2)))
 arrow(ax,13,27,24,21,color=BLUE);arrow(ax,40,27,29,21,color=BLUE)
 box(ax,7,10,44,11,'Source-domain training\nTX labels + clean validation',fc=PALE,ec=BLUE,fontsize=8)
 box(ax,68,10,29,11,'Frozen HStem\nInference',fc='#F7F9FA',ec=BLUE,fontsize=8)
 arrow(ax,82,27,82,22,color=ORANGE)
 arrow(ax,51,15.5,68,15.5,color=BLUE,style='--')
 text(ax,59,19.5,r'$\theta^*$',fontsize=9,color=BLUE)
 arrow(ax,82,10,82,4,color=BLUE);text(ax,82,1.5,'TX identity',fontsize=8)
 text(ax,28,3,'Train once; transfer parameters',fontsize=7.6,color=GRAY)
 save(fig,'fig1_system')

def architecture():
 fig,ax=canvas(7.16,2.95,100,45)
 text(ax,51,43,'Progressive local feature construction',weight='bold',fontsize=9.3)
 # Spectral/time views are schematic coordinate channels, not invented activations.
 grid(ax,1,27,6.8,9,cols=8,rr=5,fc=LIGHT)
 text(ax,4.4,38,'RF views',fontsize=8.1);text(ax,4.4,24.7,r'$N\times5$',fontsize=8.1)
 box(ax,11,27,10,9,'Shared CNN\n7, 5 kernels\n32 channels',fc=LIGHT,fontsize=8)
 arrow(ax,8,31.5,11,31.5)
 xs=[25,39,52,64,75];ww=[9,7.5,6,4.8,3.4];hh=[5.4,7,8.7,8.7,8.7]
 for i,(x,w,h) in enumerate(zip(xs,ww,hh)):
  grid(ax,x,31.5-h/2,w,h,cols=max(3,9-i),rr=4 if i==0 else 6,fc=PALE,edge=BLUE,highlight=3 if i==0 else 0)
  text(ax,x+w/2,38.4,[r'$\mathbf{H}_0$',r'$\mathbf{H}_1$',r'$\mathbf{H}_2$',r'$\mathbf{H}_3$',r'$\mathbf{Z}$'][i],fontsize=9)
  if i==0:arrow(ax,21,31.5,x,31.5)
  if i:
   arrow(ax,xs[i-1]+ww[i-1],31.5,x,31.5,color=BLUE)
   midpoint=(xs[i-1]+ww[i-1]+x)/2
   text(ax,midpoint,24.4,['','8 / 4','8 / 4','8 / 4','4 / 4'][i],fontsize=7.7)
   text(ax,midpoint,21.6,['','4 / 2','4 / 2','4 / 2','1 / 1'][i],fontsize=7.7,color=GRAY)
   text(ax,x+w/2,41,'Stage '+str(i),fontsize=8,color=BLUE)
 for y,values,col in [(16.8,['8,192 × 32','2,048 × 48','512 × 64','128 × 64','32 × 64'],INK),(13.5,['256 × 32','128 × 48','64 × 64','32 × 64','32 × 64'],GRAY)]:
  for x,w,v in zip(xs,ww,values):text(ax,x+w/2,y,v,fontsize=7.9,color=col)
 text(ax,20,16.8,'LoRa',ha='right',weight='bold',fontsize=8)
 text(ax,20,13.5,'Wi-Fi',ha='right',weight='bold',fontsize=8,color=GRAY)
 text(ax,21,23.1,'kernel / stride',ha='right',fontsize=7.8)
 # A shared attention backend is drawn separately from the hierarchy.
 arrow(ax,78.4,31.5,84,31.5,color=BLUE)
 box(ax,84,27,15,9,'Projection + position\nPre-normalization',fc=LIGHT,fontsize=7.8)
 arrow(ax,91.5,27,91.5,24)
 box(ax,84,18,15,5,'Plain MHA 1',fc=PALE,ec=BLUE,fontsize=8)
 arrow(ax,91.5,18,91.5,16)
 box(ax,84,10,15,5,'Plain MHA 2',fc=PALE,ec=BLUE,fontsize=8)
 arrow(ax,91.5,10,91.5,7)
 text(ax,91.5,4.9,'LN → mean → TX head',fontsize=7.7)
 # Local aggregation detail: two adjacent outputs share four of eight input positions.
 text(ax,2,9.7,'Overlapping local windows',ha='left',weight='bold',fontsize=8)
 for i in range(12):box(ax,2+i*1.6,5.2,1.6,2.7,fc=PALE,ec='white',lw=.4)
 ax.add_patch(Rectangle((2,5.2),12.8,2.7,facecolor='none',edgecolor=BLUE,lw=.9,zorder=5))
 ax.add_patch(Rectangle((8.4,4.6),12.8,3.9,facecolor='none',edgecolor=ORANGE,lw=.9,zorder=5))
 text(ax,11.4,2.1,'k = 8, stride = 4',fontsize=7.7)
 text(ax,48,8.6,'Stages 1–3: Conv1D → BN → GELU',fontsize=8.2)
 text(ax,48,5.3,'Stage 4: affine Conv1D',fontsize=8.2)
 text(ax,48,1.9,'Each MHA: 4 heads × 16; QKᵀ → softmax → AV; residual + LN',fontsize=7.7)
 save(fig,'fig2_architecture')

def allocation():
 fig,ax=canvas(7.16,3.0,100,48)
 text(ax,1,46,'(a) Computation placement',ha='left',weight='bold',fontsize=8.9)
 # These are real LoRa control operators after the identical shared CNN.
 labels=[('HStem',BLUE,34),('CM-LP-FR',ORANGE,22),('Long-Patch',GRAY,10)]
 for label,col,y in labels:text(ax,1,y+2,label,ha='left',weight='bold',fontsize=8.2,color=col)
 for x,w,caption,y in [(17,13,'8,192 → 2,048\n32 → 48',34),(32,11,'→ 512\n48 → 64',34),(45,9,'→ 128\n64 → 64',34),(56,8,'→ 32\n64 → 64',34),
  (17,20,'8,192 positions\n32 → 76 → 32; BN/GELU',22),(41,23,'Two grouped k = 160 branches\noffsets 0 and 180; stride 256',22),
  (17,24,'Grouped k = 340, stride 256',10),(45,19,'64 → 64 point projection',10)]:
  box(ax,x,y-1,w,6,caption,fc=PALE if y==34 else ('#F6EADF' if y==22 else LIGHT),ec=BLUE if y==34 else (ORANGE if y==22 else GRAY),fontsize=7.6)
 for y,edges in [(36,[(30,32),(43,45),(54,56)]),(24,[(37,41)]),(12,[(41,45)])]:
  for a,b in edges:arrow(ax,a,y,b,y)
 for y,mac in [(31,'25.166 + 12.583 + 4.194 + 0.524 = 42.467 M'),(19,'39.846 M at full resolution + 2.621 M projection = 42.467 M'),(7,'2.785 M grouped projection + 0.131 M point projection = 2.916 M')]:text(ax,40.5,y,mac,fontsize=7.6)
 # A distinct axis encodes actual output coordinate counts, rather than memory estimates.
 b=fig.add_axes([.735,.39,.245,.46]);names=['HStem','FR','Long-Patch'];values=[98304,622592,2048]
 b.barh([2,1,0],np.array(values)/1e3,color=[BLUE,ORANGE,GRAY],height=.55,edgecolor=INK,linewidth=.4)
 b.set(yticks=[2,1,0],yticklabels=names,xlim=(0,760),xlabel='Largest tokenizer output\n(thousand coordinates)')
 b.tick_params(axis='y',length=0);b.tick_params(axis='both',labelsize=7.6);b.xaxis.label.set_size(7.7);tidy(b,'x')
 for y,val in zip([2,1,0],values):b.text(val/1e3+10,y,f'{val/1e3:.1f}',va='center',fontsize=7.6)
 text(ax,73,46,'(b) Intermediate feature size',ha='left',weight='bold',fontsize=8.9)
 # Nominal support sketch; FR's central gap is the probed convolution-path support.
 text(ax,1,2.9,'(c) Same nominal span: 350 positions; token jump: 256; overlap: 94',ha='left',fontsize=8,weight='bold')
 ax.plot([72,98],[6.5,6.5],color=BLUE,lw=2)
 ax.plot([72,84.6],[3.8,3.8],color=ORANGE,lw=2);ax.plot([85.4,98],[3.8,3.8],color=ORANGE,lw=2)
 text(ax,85,1.1,'FR: 340 active positions in probe',fontsize=7.4)
 save(fig,'fig3_allocation')

if __name__=='__main__':
 system();architecture();allocation()
 print('Three new vector schematics exported.')
