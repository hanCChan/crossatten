"""Single pre-accuracy CM-LP-FR candidate. No scientific-data loader/trainer."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/s46_compute_matched'))
from model import archived_build,shared_hash,stable_seed

class FullRankLongPatch(nn.Module):
    """Tap sets 0..159 and 180..339; one shared output bias, not two."""
    def __init__(self):
        super().__init__()
        self.pre=nn.Sequential(nn.Conv1d(32,76,1),nn.BatchNorm1d(76),nn.GELU(),nn.Conv1d(76,32,1))
        self.left=nn.Conv1d(32,64,160,stride=256,groups=8,bias=True)
        self.right=nn.Conv1d(32,64,160,stride=256,groups=8,bias=False)
    def forward(self,x):
        x=F.pad(self.pre(x),(42,42))
        return self.left(x)+self.right(x[...,180:])

def build_fr(seed,classes=10):
    m=archived_build('P0',seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(stable_seed('S46B-CM-LP-FR',seed))
        m.net.embedder.cnn_stem.tokenize=FullRankLongPatch()
    if classes!=10:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stable_seed('S47-common-head',seed))
            m.net.classifier=nn.Linear(64,classes)
    return m

def require_formal_authorization(registration):
    if registration.get('status')!='FROZEN_AUTHORIZED' or registration.get('author_confirmed') is not True:
        raise PermissionError('This round permits engineering checks only, not formal training.')

def convolution_accounting(tokenizer):
    rows=[];handles=[]
    def hook(name):
        def observe(m,x,y):
            rows.append(dict(layer=name,input_length=x[0].shape[-1],output_length=y.shape[-1],
                input_channels=m.in_channels,output_channels=m.out_channels,kernel=m.kernel_size[0],groups=m.groups,
                macs=int(y.shape[-1]*m.out_channels*(m.in_channels//m.groups)*m.kernel_size[0])))
        return observe
    for name,m in tokenizer.named_modules():
        if isinstance(m,nn.Conv1d):handles.append(m.register_forward_hook(hook(name)))
    tokenizer.eval()
    with torch.no_grad():output=tokenizer(torch.zeros(1,32,8192))
    for h in handles:h.remove()
    assert list(output.shape)==[1,64,32]
    return rows

def output_kernel_rank(tokenizer):
    # Explicit grouped 64 x (32*340) sparse long-kernel matrix.
    matrix=torch.zeros(64,32,340,dtype=torch.float64)
    for group in range(8):
        out=slice(group*8,(group+1)*8);inc=slice(group*4,(group+1)*4)
        matrix[out,inc,:160]=tokenizer.left.weight[out].detach().double()
        matrix[out,inc,180:340]=tokenizer.right.weight[out].detach().double()
    flat=matrix.flatten(1)
    singular=torch.linalg.svdvals(flat)
    rank=int(torch.linalg.matrix_rank(flat))
    return dict(rank=rank,shape=list(flat.shape),smallest_singular_value=float(singular.min()),
                condition_number=float(singular.max()/singular.min()),
                scope='Initialized long-spatial projection; not learned feature rank or whole-network capacity equality.')

def ranges(indices):
    values=indices.tolist();result=[]
    for x in values:
        if result and result[-1][1]==x-1:result[-1][1]=x
        else:result.append([x,x])
    return result

def gradient_support(model,through_shared_cnn=False):
    model.eval();gen=torch.Generator().manual_seed(460201)
    x=(.1*torch.randn(1,5 if through_shared_cnn else 32,8192,generator=gen)).requires_grad_()
    stem=model.net.embedder.cnn_stem
    h=stem.stem(x) if through_shared_cnn else x
    y=stem.tokenize(h);value=(y[0,:,1]*torch.linspace(.1,1.,64)).sum()
    grad=torch.autograd.grad(value,x)[0]
    active=(grad.abs().amax(1)[0]>0).nonzero().flatten()
    return dict(token_index=1,active_positions=len(active),span=int(active[-1]-active[0]+1),ranges_inclusive=ranges(active),
                scope='Shared-CNN input RF-view index grid with frozen BN' if through_shared_cnn else 'Shared-CNN output index grid with frozen BN')
