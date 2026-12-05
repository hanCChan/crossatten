"""One frozen hierarchy; input-length adaptations are fixed arithmetic rules."""
from c61_common import *
import sys,copy,math
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(ROOT/'research/s60_depth'))
import study as s
from study import torch,F,np
sys.path.insert(0,str(ROOT/'research/s55_wisig_hstem'))
import baseline_s55 as wifi
from s56_common import setup,cpu_state,state_sha,rng_state,restore_rng


def configuration(depth=4,**kw):
    c=dict(depth=depth,token_count=32,backend_depth=2,use_bn=True,use_gelu=True,augmentation='A2')
    c.update(kw);return c


def hierarchy(c,waveform):
    base=s.spec(c['depth']);layers=copy.deepcopy(base['layers'])
    if waveform=='WiSig':
        strides={2:[4,2],3:[2,2,2],4:[2,2,2,1],5:[2,2,2,1,1]}[c['depth']]
        for i,(l,stride) in enumerate(zip(layers,strides)):
            kernel=2*stride if i<len(layers)-1 else stride
            # Channel grouping is part of the frozen core, not a waveform-specific search.
            l.update(stride=stride,kernel=kernel,padding_left=(kernel-stride)//2,padding_right=(kernel-stride+1)//2)
    if c['token_count']!=32:
        l=layers[-1];stride=l['stride']*32//c['token_count'];kernel=max(l['kernel'],stride)
        l.update(stride=stride,kernel=kernel,padding_left=(kernel-stride)//2,padding_right=(kernel-stride+1)//2)
    return layers


def tokenizer(c,seed,waveform):
    layers=[]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s.stable_seed('S61-tokenizer',waveform,semantic(c),seed))
        for i,l in enumerate(hierarchy(c,waveform)):
            layers.extend([torch.nn.ConstantPad1d((l['padding_left'],l['padding_right']),0.),
                torch.nn.Conv1d(l['in_channels'],l['out_channels'],l['kernel'],l['stride'],groups=l['groups'])])
            if i<c['depth']-1:
                if c['use_bn']:layers.append(torch.nn.BatchNorm1d(l['out_channels']))
                if c['use_gelu']:layers.append(torch.nn.GELU())
    return torch.nn.Sequential(*layers)


class RawWiSig(torch.nn.Module):
    def __init__(self,c,seed,dataset,control):
        super().__init__();self.feature_model=wifi.build(dataset,wifi.METHODS[1 if control else 0],seed)
        self.feature_model.net.frequency.tokenize=tokenizer(c,seed,'WiSig') if not control else flat_wifi(c,seed)
    def forward(self,x):return self.feature_model(wifi.features(x))


def build(c,seed,dataset='TMC',control=False):
    iswifi=dataset in ('ManyRx','ManySig')
    m=RawWiSig(c,seed,dataset,control) if iswifi else s.build('FR' if control else 'H'+str(c['depth']),seed)
    core=m.feature_model.net if iswifi else m.net
    enc=core.encoder
    if not iswifi and not control:
        tok=core.embedder.cnn_stem.tokenize
        # Preserve S60 initialization exactly for ordinary32-token variants.
        if c['token_count']!=32:
            core.embedder.cnn_stem.tokenize=tokenizer(c,seed,'LoRa')
        else:
            for name,layer in list(tok.named_children()):
                if (not c['use_bn'] and isinstance(layer,torch.nn.BatchNorm1d)) or (not c['use_gelu'] and isinstance(layer,torch.nn.GELU)):
                    tok[int(name)]=torch.nn.Identity()
    if c['backend_depth']<2:enc.blocks=torch.nn.ModuleList(list(enc.blocks)[:c['backend_depth']])
    elif c['backend_depth']>2:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(s.stable_seed('S61-MHA',seed));enc.blocks.extend([copy.deepcopy(enc.blocks[-1]) for _ in range(c['backend_depth']-2)])
            for block in list(enc.blocks)[2:]:
                for layer in block.modules():
                    if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
    if c['token_count']!=32:
        enc.position=torch.nn.Parameter(F.interpolate(enc.position.transpose(1,2),size=c['token_count'],mode='linear',align_corners=False).transpose(1,2).contiguous())
        enc.num_patches=c['token_count']
    if not iswifi:
        with torch.random.fork_rng(devices=[]):
            if core.classifier.out_features!=10:raise ValueError('LoRa class mapping changed')
    return m


def flat_wifi(c,seed):
    n=256;cin=32;rf=1;jump=1;target=0
    for l in hierarchy(c,'WiSig'):
        n=(n+l['padding_left']+l['padding_right']-l['kernel'])//l['stride']+1
        target+=n*cin*l['out_channels']*l['kernel']//l['groups'];cin=l['out_channels']
        rf+=(l['kernel']-1)*jump;jump*=l['stride']
    assert n==c['token_count'];stride=256//n;kernel=max(rf,stride)
    # Active pointwise processing plus one genuine long projection; no dummy operations.
    candidates=[]
    for groups in (1,2,4,8,16):
        for mid in range(4,257):
            mac=256*64*mid+n*(32//groups)*64*kernel+2*n*64*64
            candidates.append((abs(mac-target),mid,groups,mac))
    _,mid,groups,mac=min(candidates)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s.stable_seed('S61-FR-WiSig',seed))
        result=torch.nn.Sequential(torch.nn.Conv1d(32,mid,1),torch.nn.BatchNorm1d(mid),torch.nn.GELU(),torch.nn.Conv1d(mid,32,1),
            torch.nn.ConstantPad1d(((kernel-stride)//2,(kernel-stride+1)//2),0),
            torch.nn.Conv1d(32,64,kernel,stride,groups=groups),torch.nn.BatchNorm1d(64),torch.nn.GELU(),
            torch.nn.Conv1d(64,64,1),torch.nn.BatchNorm1d(64),torch.nn.GELU(),torch.nn.Conv1d(64,64,1))
    result.accounting=dict(target_MAC=target,actual_MAC=mac,relative_MAC_error=(mac-target)/target,
        nominal_RF_before_shared_CNN=rf,parameters_matched=False)
    return result


def transformed(x,c,seed,epoch,rngs=None):
    from physical import augmented_views,Channel,generator,rotate,channels,complex_iq,awgn
    rngs=rngs or [generator(s.stable_seed('S51-view',seed,epoch,n)) for n in range(3)]
    mode=c['augmentation']
    if mode=='A':return awgn(x,0,50,rngs[2]),1
    if x.shape[-1]==8192:
        if mode=='A2':return augmented_views(x,'A2',150,Channel('cuda'),rngs),2
        z=torch.cat((x,x));osc,prop,noise=rngs
        hz=(2*torch.rand((len(z),1),device=z.device,generator=osc)-1)*150
        phase=(2*torch.rand((len(z),1),device=z.device,generator=osc)-1)*math.pi
        if mode!='two_view_AWGN':z=rotate(z,0*hz if mode=='no_CFO' else hz,0*phase if mode=='no_phase' else phase)
        if mode in ('no_CFO','no_phase'):return augmented_channel(z,prop,noise,Channel('cuda')),2
        if mode=='no_channel':
            use=torch.rand(len(z),device=z.device,generator=prop)<.5;out=awgn(z,0,50,noise)
            if use.any():out[use]=awgn(z[use],10,40,prop)
            return out,2
        if mode=='two_view_AWGN':return awgn(z,0,50,noise),2
        raise ValueError(mode)
    if x.shape[-1]!=256:raise ValueError('Unregistered physical input length')
    z=torch.cat((x,x));osc,prop,noise=rngs;n=torch.arange(256,device=z.device)[None]
    hz=(2*torch.rand((len(z),1),device=z.device,generator=osc)-1)*3750
    phase=(2*torch.rand((len(z),1),device=z.device,generator=osc)-1)*math.pi
    if mode=='no_CFO':hz=0*hz
    if mode=='no_phase':phase=0*phase
    value=torch.complex(z[:,0],z[:,1])*torch.exp(1j*(2*math.pi*hz*n/25e6+phase))
    z=torch.stack((value.real,value.imag),1);use=torch.rand(len(z),device=z.device,generator=prop)<.5
    out=awgn(z,0,50,noise)
    if use.any():
        part=z[use]
        if mode=='no_channel':
            out[use]=awgn(part,10,40,prop);return out,2
        g=torch.randn(len(part),3,2,device=z.device,generator=prop);g=torch.view_as_complex(g)*torch.tensor([1.,.5,.25],device=z.device)
        value=torch.complex(part[:,0],part[:,1]);y=g[:,0,None]*value
        for k,delay in ((1,1),(2,3)):y=y+g[:,k,None]*F.pad(value[:,:-delay],(delay,0))
        out[use]=awgn(torch.stack((y.real,y.imag),1),10,40,prop)
    return out,2


def augmented_channel(z,prop,noise,channel):
    from physical import awgn,channels,complex_iq
    use=torch.rand(len(z),device=z.device,generator=prop)<.5;out=awgn(z,0,50,noise)
    if use.any():out[use]=channels(channel(complex_iq(z[use]),prop))
    return out
