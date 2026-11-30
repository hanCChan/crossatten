"""Export frozen plot inputs and existing artwork; never draw or run a model."""
from __future__ import annotations

import csv
from collections import defaultdict
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pymupdf

from build_tables import HERE, ROOT, read_inputs, git_bytes

DEST=ROOT/'FIGURE_HANDOFF'
FEATURE_ROOT=ROOT.parent/'s25-tifs-integration/25-tifs-integration/features'
FIGURES=[('cross_receiver_system','Cross-receiver system'),
         ('identification_pipeline','RF representation, HStem and attention'),
         ('matched_tokenizers','Matched tokenizers and convolution-path support'),
         ('receiver_performance','Native per-receiver accuracy'),
         ('native_efficiency','Native accuracy and deployment cost'),
         ('paired_tokenizers','Six paired tokenizer fits'),
         ('mechanism_ablations','Kernel controls and BN x GELU'),
         ('representation_geometry','Source geometry and model-specific PCA')]
METHODS={'h0':'HStem','ma':'Ma Spec+Siamese','ce':'Shen-CE','dann':'Shen-DANN','gul':'Gul Federated'}
ARMS={'H0':'HStem','P0':'Patch-Lite','LP':'Long-Patch','S1':'Round-trip kernel',
      'H1':'Expanded interpolated kernel','H2':'HStem without intermediate BN',
      'LA':'HStem without intermediate GELU','H2_LA':'HStem without intermediate BN or GELU',
      'S2':'HStem with channel affine instead of intermediate BN'}
SESSIONS={'native':'Native baseline evaluation (S42 historical references)',
          'matched':'Matched tokenizer GPU evaluation (S26)',
          'factorial':'BN-GELU factorial (S28AC A)',
          'geometry':'Frozen source-validation geometry (S25)'}
FILES={};TABLES={};SOURCES={};CHECKS={}

def digest(payload):return hashlib.sha256(payload).hexdigest()
def filehash(p):return digest(p.read_bytes())
def dump(rel,value):
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    FILES[rel]={'kind':'generated_metadata'}
    return p
def note(rel,value):
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(value,encoding='utf-8',newline='\n');FILES[rel]={'kind':'handoff_documentation'}
def store(rel,payload,source):
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(payload)
    FILES[rel]={'kind':'exact_source_copy','source':source,'source_sha256':digest(payload)}
    return p
def git_source(key,revision,path):
    commit=git_bytes('rev-parse',revision).decode().strip()
    payload=git_bytes('show',f'{commit}:{path}')
    record={'commit':commit,'path':path,'sha256':digest(payload)}
    SOURCES[key]=record
    store('raw_evidence/'+key+Path(path).suffix,payload,record)
    return payload
def rows_from(payload):return list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
def cell(v):return json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(list,dict)) else v
def unit(name):
    if name.endswith('_pct'):return 'percent (0-100)'
    if name.endswith('_pp'):return 'percentage points'
    if name.endswith('_ms'):return 'milliseconds'
    if name.endswith('_bytes'):return 'bytes'
    if name.endswith('_MiB'):return 'MiB = 2^20 bytes'
    if name in ('pc1','pc2'):return 'unitless, model-specific PCA coordinates'
    if name in ('acc_fraction','macro_f1_fraction','recall','precision','F1','RX_accuracy','RX_macroF1'):return 'fraction (0-1)'
    if name in ('between_tx','conditional_rx','within_tx_rx','total'):return 'squared L2-normalized feature distance'
    if name.startswith('tx_to_') or name.endswith('_fraction') or name=='explained_variance_fraction':return 'dimensionless ratio'
    if name in ('packets_per_second',):return 'packets per second'
    if name in ('params','tx_params','packet_count','correct_count','packets','correct','kernel','stride','padding','groups','length','channels','input_channels','output_channels','R','J'):return 'count (see protocol for coordinate semantics)'
    if name=='ce' or name.endswith('_CE'):return 'mean cross entropy (natural-log units)'
    return 'identifier / metadata / source-defined value; see protocol and raw evidence'
def table(rel,rows,description,sources,units=None):
    assert rows,rel
    fields=list(dict.fromkeys(k for r in rows for k in r))
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows({k:cell(v) for k,v in r.items()} for r in rows)
    TABLES[rel]={'rows':len(rows),'description':description,'sources':sources,
                'columns':{k:(units or {}).get(k,unit(k)) for k in fields}}
    FILES[rel]={'kind':'lossless_numeric_export','sources':sources}
    return p
def close(a,b,tol=1e-10):assert np.isclose(a,b,atol=tol,rtol=0),(a,b)

def source_inventory(values,origins):
    for k,o in origins.items():
        b=git_source(k,o['commit'],o['path']);assert digest(b)==o['sha256'],k
    extra={
      'fig04_native_rx_seed':('ma','research/s42_lora_baselines/evidence/RX_METRICS.csv'),
      'fig06_tx_rx_counts':('structure','26-long-patch-control/tx_rx.csv'),
      'fig07_kernel_receiver':('kernel_controls','22-mechanism-closure/receiver_metrics.csv'),
      'fig07_factorial_tx_rx':('factorial','28ac-mechanism-training/A_rx_tx.csv'),
      'fig08_geometry_csv':('geometry','25-tifs-integration/mechanism_geometry.csv'),
      'fig08_registration':('geometry','25-tifs-integration/registration.json'),
    }
    extra_rows={}
    for k,(parent,path) in extra.items():
        b=git_source(k,origins[parent]['commit'],path)
        extra_rows[k]=rows_from(b) if path.endswith('.csv') else json.loads(b)
    protocol=json.loads(git_source('protocol','HEAD','configs/protocol.json'))
    return extra_rows,protocol

def architecture(values,protocol):
    stages=values['method_geometry']['hierarchical_stages']
    layers=[dict(layer='RF views',operation='I, Q, S, A, phi',length=8192,channels=5,R='',J='',first_center='',scope='mixed time/frequency index convention'),
      dict(layer='Shared CNN 1',operation='Conv1D + BN + LeakyReLU',kernel=7,stride=1,padding=3,groups=1,input_channels=5,output_channels=32,length=8192,channels=32,R=7,J=1,first_center=0),
      dict(layer='Shared CNN 2',operation='Conv1D + BN + LeakyReLU',kernel=5,stride=1,padding=2,groups=1,input_channels=32,output_channels=32,length=8192,channels=32,R=11,J=1,first_center=0)]
    for i,s in enumerate(stages,1):
        layers.append(dict(layer=f'HStem Stage {i}',operation='Conv1D + BN + GELU' if i<4 else 'Affine Conv1D',
          kernel=s['kernel'],stride=s['stride'],padding=s['padding'],groups=1,input_channels=s['input_channels'],
          output_channels=s['output_channels'],length=s['length'],channels=s['output_channels'],
          R=s['local_support'],J=s['token_jump'],first_center=s['center']))
    for name,op,n,c in [('Input preparation','Linear 64->64 + learned 32x64 position + LN',32,64),
      ('MHA block 1','4 heads x 16 dimensions; output projection + residual + LN',32,64),
      ('MHA block 2','same structure, independent weights',32,64),('Final LN','LayerNorm',32,64),
      ('Mean pooling','mean over 32 positions',1,64),('TX head','Linear 64->10; logits only',1,10)]:
        layers.append(dict(layer=name,operation=op,length=n,channels=c))
    table('fig01_03/layers_and_tensors.csv',layers,'Tensor dimensions are positions x channels; prepend B for batch. Conv1D implementation is B x C x N. R/J are five-view-grid convolution-path coordinates.', ['method_geometry','current_model_sources'])
    transforms=[
      dict(tensor='aligned IQ, real layout',shape='B x 2 x 8192',dtype_semantics='real I/Q channels',index='time sample n'),
      dict(tensor='complex IQ and RMS-normalized IQ',shape='B x 8192',dtype_semantics='complex',index='time sample n'),
      dict(tensor='FFT',shape='B x 8192',dtype_semantics='complex DFT',index='signed frequency bin k; spacing fs/N'),
      dict(tensor='TrueIB mask',shape='8192 (broadcast across B)',dtype_semantics='fixed binary; bins -512 through 512 inclusive',index='signed frequency bin k'),
      dict(tensor='IFFT reconstructed IQ',shape='B x 8192',dtype_semantics='complex; original sampling rate retained',index='time sample n'),
      dict(tensor='I,Q,A,phi',shape='B x 8192 each',dtype_semantics='four real time-indexed views',index='time sample n'),
      dict(tensor='S',shape='B x 8192',dtype_semantics='real log-magnitude sample-z-score',index='fftshift frequency bin k*'),
      dict(tensor='five-view F, mathematical layout',shape='B x 8192 x 5',dtype_semantics='real; ordered I,Q,S,A,phi',index='shared row ordering is a convention, not equal physical axes'),
      dict(tensor='five-view F, Conv1D layout',shape='B x 5 x 8192',dtype_semantics='transpose of mathematical layout',index='last axis is the mixed-view ordering'),
      dict(tensor='h0, shared CNN output',shape='B x 32 x 8192 (Conv1D); B x 8192 x 32 (mathematical)',dtype_semantics='real',index='feature-grid positions'),
      dict(tensor='HStem stage1 output',shape='B x 48 x 2048',dtype_semantics='real Conv1D layout',index='feature-grid positions'),
      dict(tensor='HStem stage2 output',shape='B x 64 x 512',dtype_semantics='real Conv1D layout',index='feature-grid positions'),
      dict(tensor='HStem stage3 output',shape='B x 64 x 128',dtype_semantics='real Conv1D layout',index='feature-grid positions'),
      dict(tensor='HStem stage4 output',shape='B x 64 x 32',dtype_semantics='real Conv1D layout, affine stage',index='token positions'),
      dict(tensor='token sequence',shape='B x 32 x 64',dtype_semantics='transpose of stage4 output',index='token position then feature width')]
    table('fig01_03/rf_transform_tensor_shapes.csv',transforms,'Intermediate signal and tokenizer tensors; B is arbitrary batch size.', ['current_model_sources','current_manuscript'])
    attention=[
      dict(tensor='input projection weight / bias',shape='64 x 64 / 64',operation='affine 64 -> 64'),
      dict(tensor='learned positional table',shape='1 x 32 x 64',operation='broadcast add across batch'),
      dict(tensor='U0 after input LN',shape='B x 32 x 64',operation='input preparation'),
      dict(tensor='fused QKV weight / bias, per block',shape='192 x 64 / 192',operation='affine 64 -> 3*64'),
      dict(tensor='projected Q,K,V before head split, each',shape='B x 32 x 64',operation='three projections of the same input'),
      dict(tensor='Q,K,V after head split, each',shape='B x 4 x 32 x 16',operation='4 heads x width16'),
      dict(tensor='scaled QK^T and row-softmax weights',shape='B x 4 x 32 x 32',operation='divide logits by sqrt(16)=4, row softmax'),
      dict(tensor='attention-weighted V',shape='B x 4 x 32 x 16',operation='softmax(QK^T/4) @ V'),
      dict(tensor='concatenated heads',shape='B x 32 x 64',operation='concat along head features'),
      dict(tensor='output weight / bias, per block',shape='64 x 64 / 64',operation='affine 64 -> 64'),
      dict(tensor='identity residual, sum, and post-add LN output',shape='B x 32 x 64 each',operation='LN(U + attention_output)'),
      dict(tensor='LN trainable scale / bias',shape='64 / 64 per LN',operation='independent input LN, each block LN and final LN'),
      dict(tensor='final LN sequence',shape='B x 32 x 64',operation='unchanged sequence width'),
      dict(tensor='mean-pooled embedding',shape='B x 64',operation='mean over token axis'),
      dict(tensor='TX classifier weight / bias',shape='10 x 64 / 10',operation='affine 64 -> 10'),
      dict(tensor='TX logits',shape='B x 10',operation='maximum-logit decision; no additional inference softmax')]
    table('fig01_03/attention_tensor_and_parameter_shapes.csv',attention,'PyTorch affine weight layout is output x input. The two blocks have independent parameters.', ['current_model_sources','current_manuscript'])
    parameters=[]
    for r in layers:
        if 'kernel' not in r:continue
        cin,cout,k=r['input_channels'],r['output_channels'],r['kernel']
        parameters.append(dict(layer=r['layer'],conv_weight_shape=f'{cout} x {cin} x {k}',conv_bias_shape=str(cout),BN_scale_bias_shapes=f'{cout} / {cout}' if 'BN' in r['operation'] else 'none',BN_running_mean_var_shapes=f'{cout} / {cout}' if 'BN' in r['operation'] else 'none'))
    parameters.extend([dict(layer='Long-Patch grouped projection',conv_weight_shape='64 x 4 x 340',conv_bias_shape='64',BN_scale_bias_shapes='none'),dict(layer='Long-Patch pointwise mix',conv_weight_shape='64 x 64 x 1',conv_bias_shape='64',BN_scale_bias_shapes='none'),dict(layer='Patch-Lite grouped projection',conv_weight_shape='80 x 4 x 256',conv_bias_shape='80',BN_scale_bias_shapes='none'),dict(layer='Patch-Lite pointwise mix',conv_weight_shape='64 x 80 x 1',conv_bias_shape='64',BN_scale_bias_shapes='none')])
    table('fig01_03/convolution_parameter_shapes.csv',parameters,'Convolution weight layout is output_channels x (input_channels/groups) x kernel. No module execution is used.', ['current_model_sources'])
    matches=[dict(model='Long-Patch',layer='Grouped Conv1D',kernel=340,stride=256,padding=42,groups=8,input_channels=32,output_channels=64,length=32,R=350,J=256,first_center=127.5),
             dict(model='Long-Patch',layer='Pointwise mix',kernel=1,stride=1,padding=0,groups=1,input_channels=64,output_channels=64,length=32,R=350,J=256,first_center=127.5),
             dict(model='Patch-Lite',layer='Grouped Conv1D',kernel=256,stride=256,padding=0,groups=8,input_channels=32,output_channels=80,length=32,R=266,J=256,first_center=127.5),
             dict(model='Patch-Lite',layer='Pointwise mix',kernel=1,stride=1,padding=0,groups=1,input_channels=80,output_channels=64,length=32,R=266,J=256,first_center=127.5)]
    table('fig01_03/matched_tokenizer_layers.csv',matches,'Both paths feed the unchanged 32 x 64 backend.', ['method_geometry','current_model_sources'])
    geometry=[]
    for j in range(32):
        geometry.append(dict(token_index=j,nominal_first_index=256*j-47,nominal_last_index=256*j+302,
          center=127.5+256*j,nominal_support=350,jump=256,adjacent_overlap=94,
          left_padding_positions=max(0,47-256*j),right_padding_positions=max(0,256*j+302-8191)))
    table('fig01_03/nominal_token_supports.csv',geometry,'Inclusive integer supports on the five-view grid, BN frozen; not complete IQ support.', ['method_geometry'])
    graph=[]
    for i,(lo,hi) in enumerate([(214,553),(54,137),(14,33),(4,7),(1,1)]):
        graph.append(dict(level=f'h{i}',participating_first_index=lo,participating_last_index=hi,support_per_position=[11,18,46,158,350][i],jump=[1,4,16,64,256][i],first_center=[0,1.5,7.5,31.5,127.5][i]))
    table('fig01_03/interior_token1_dependency_ranges.csv',graph,'Full participating intervals for output token 1. Each output of layers 1-3 uses taps [4i-2,4i+5]; layer 4 uses [4i,4i+3].', ['method_geometry'])
    dump('fig01_03/network.json',dict(input=dict(batch_layout='B x 2 x 8192',sample_rate_Hz=1_000_000,bandwidth_Hz=125_000,enrolled_tx=list(range(31,41))),
      preprocessing=['aligned IQ','RMS','FFT','inclusive mask |f|<=62500 Hz','IFFT','five views'],
      views={'time_indexed':['I','Q','A','phi'],'frequency_indexed':['S (fftshift DFT-bin ordering)'],'input_convention':'row [I[i],Q[i],S[i],A[i],phi[i]]; indices have distinct physical semantics'},
      main_flow=[r['layer'] for r in layers],compute_direction='bottom to top for the current main network and paired-tokenizer comparison',
      attention=dict(blocks=2,heads=4,head_width=16,weights='independent per block',sequence_length=32,
        operations=['affine Q/K/V projections','row softmax(QK^T/4)V','four-head concat','affine output projection','identity residual add','post-add LN'],ffn=False,cross_attention=False,decoder=False),
      prediction='10 linear TX logits; no softmax classification layer in the inference diagram',
      local_support_warning='Nominal convolution-path support with frozen BN is not end-to-end physical IQ dependence; FFT, global normalization and attention are global.',
      protocol=protocol))
    # This is the exact manuscript formula/method source, not a paraphrased equation set.
    main=(HERE/'main.tex').read_text(encoding='utf-8')
    a=main.index('\\section{Proposed Hierarchical RF Tokenization}')
    b=main.index('\\section{Experimental Setup}',a)
    note('fig01_03/exact_manuscript_method.tex',main[a:b])
    system=main.index('\\section{System Model')
    note('fig01_03/exact_system_model.tex',main[system:a])
    note('fig01_03/ARCHITECTURE_NOTES.zh-CN.txt',
      '这是现有模型的技术交接，不是新图设计。全部公式见 exact_manuscript_method.tex，完整 LaTeX 见 manuscript/。\n'
      'Fig.1：同一组十个已注册 TX；每折五个 source RX 负责训练和源验证，其余五个 RX 为该折评估；两折交换角色。源验证只选择 checkpoint；推断使用冻结模型，不做目标 RX 适配。箭头权重传递不表示评估数据用于训练。\n'
      'Fig.2：主路径自下而上。Shared CNN 的两个卷积各接 BN 和 LeakyReLU。HStem 前三层 Conv1D+BN+GELU，第四层仅 affine Conv1D。不要添加 FFN、Decoder、Cross-Attention 或 softmax 分类头。\n'
      'Fig.3：两种 tokenizer 必须共享 h0 输入和 32x64 输出。Long-Patch 的两个卷积合成 affine mapping；HStem 的 GELU 导数使 Jacobian 与输入有关。\n'
      '核索引均为零基、区间端点包含。token j 的名义支持 [256j-47,256j+302]，首中心127.5，步长256，重叠94。边界以 padding 处理。\n'
      '示意信号不是冻结样本，应标记 schematic；S 通道索引是频率，其余四通道索引是时间。\n')

def figure4(values,extra):
    source=extra['fig04_native_rx_seed'];assert len(source)==120
    rows=[]
    for r in source:
        rows.append(dict(evaluation_session=SESSIONS['native'],method=r['method'],method_label=METHODS[r['method']],fold=int(r['fold']),seed=int(r['seed']),rx=r['rx'],
          acc_fraction=float(r['acc']),accuracy_pct=100*float(r['acc']),macro_f1_fraction=float(r['macro_f1']),ce=float(r['ce'])))
    assert len({(r['method'],r['fold'],r['seed'],r['rx']) for r in rows})==120
    for method,result in values['ma']['methods'].items():
        for rx,expected in result['receiver_accuracy'].items():close(np.mean([r['acc_fraction'] for r in rows if r['method']==method and r['rx']==rx]),expected)
    table('fig04/per_rx_per_method_per_seed.csv',rows,'All 4 methods x 10 held RX x 3 seeds; 120 rows. Original fractions retained and percentages are exact x100 conversions.', ['fig04_native_rx_seed','ma'])
    means=[dict(method=m,method_label=METHODS[m],rx=rx,accuracy_pct=100*v,evaluation_session=SESSIONS['native'],seeds=3) for m,r in values['ma']['methods'].items() for rx,v in r['receiver_accuracy'].items()]
    table('fig04/current_plotted_receiver_means.csv',means,'Exactly the receiver means used in current Fig.4(a).', ['ma'])
    table('fig04/current_paired_hstem_minus_ma.csv',[dict(rx=rx,delta_pp=-v) for rx,v in values['ma']['paired_ma_minus']['h0']['per_rx_pp'].items()], 'Current Fig.4(b); sign inverted from stored Ma-minus-HStem; all unfavorable RX retained.', ['ma'])
    fits=[]
    for m in METHODS:
        if m=='gul':continue
        for f in (0,1):
            for s in (201,202,203):fits.append(dict(method=m,fold=f,seed=s,accuracy_pct=float(np.mean([r['accuracy_pct'] for r in rows if (r['method'],r['fold'],r['seed'])==(m,f,s)]))))
    table('fig04/six_fit_means.csv',fits,'RX-equal five-receiver mean per fit; the displayed method accuracy averages six fits.', ['fig04_native_rx_seed'])
    CHECKS['fig04_native_rows']=120

def figure5(values):
    costs=[];samples=[]
    for session,key in [('CURRENT_FIG5_S43_SHARED','gul_cost'),('EARLIER_S42_SHARED','native_cost')]:
        for m,r in values[key]['rows'].items():
            for b,measurement in r['batches'].items():
                raw=measurement.get('samples_ms',measurement.get('sample_ms',[]))
                if raw:
                    close(float(np.median(raw)),measurement['p50_ms'],1e-9)
                    close(float(np.quantile(raw,.95)),measurement['p95_ms'],1e-9)
                if 'packets_per_second' in measurement:close(1000*int(b)/measurement['p50_ms'],measurement['packets_per_second'],1e-7)
                costs.append(dict(session=session,method=m,method_label=METHODS[m],batch_size=int(b),params=r['params'],tx_params=r.get('tx_params',''),
                  p50_ms=measurement['p50_ms'],p95_ms=measurement['p95_ms'],packets_per_second=measurement.get('packets_per_second',1000*int(b)/measurement['p50_ms']),
                  peak_pytorch_allocated_bytes=measurement.get('peak_pytorch_allocated_bytes',''),
                  peak_pytorch_allocated_MiB=measurement['peak_pytorch_allocated_bytes']/2**20 if 'peak_pytorch_allocated_bytes' in measurement else '',
                  checkpoint_sha256=r.get('checkpoint_sha256',''),in_current_fig5=int(session=='CURRENT_FIG5_S43_SHARED' and m in ('h0','ma','dann'))))
                samples.extend(dict(session=session,method=m,batch_size=int(b),sample_index=i,latency_ms=x) for i,x in enumerate(raw))
    table('fig05/cost_measurements.csv',costs,'Existing raw benchmark summaries; sessions remain separate. Gul is context, not a current Fig.5 mark.', ['gul_cost','native_cost'])
    table('fig05/latency_samples.csv',samples,'All stored timing samples, without rerunning a benchmark or synthesizing repeated values.', ['gul_cost','native_cost'])
    plot=[]
    for m in ('h0','ma','dann','ce'):
        r=values['gul_cost']['rows'].get(m)
        ext=next((x for x in values['external_cost']['rows'] if (x['method'],x['view'])==(m,'native')),None)
        plot.append(dict(method=m,method_label=METHODS[m],accuracy_pct=100*values['ma']['methods'][m]['acc'],accuracy_session=SESSIONS['native'],
          params=r['params'] if r else ext['params'],cost_session='S43 shared GPU session' if r else 'earlier Native checkpoint accounting',
          batch128_packets_per_second=r['batches']['128']['packets_per_second'] if r else '',
          batch128_p50_ms=r['batches']['128']['p50_ms'] if r else '',
          shared_timing_availability='available' if r else 'NOT_MEASURED_IN_SHARED_SESSION; blank is missing, not zero'))
    table('fig05/current_plotted_points.csv',plot,'Exactly Fig.5 marks. Shen-CE has a parameter/accuracy point but no shared-session throughput point.', ['ma','gul_cost','external_cost'])
    table('fig05/native_method_accuracies.csv',[dict(method=m,method_label=METHODS[m],accuracy_pct=100*r['acc'],fit_sd_pp=100*r['fit_sd'],worst_rx_accuracy_pct=100*r['worst_rx_acc']) for m,r in values['ma']['methods'].items()], 'Native six-fit RX-equal accuracy and sample fit SD.', ['ma'])

def figure6(values,extra):
    groups=defaultdict(lambda:[0,0])
    for r in extra['fig06_tx_rx_counts']:
        k=(r['arm'],int(r['fold']),int(r['seed']),r['rx']);groups[k][0]+=int(r['correct']);groups[k][1]+=int(r['packets'])
    assert len(groups)==90
    rows=[dict(arm=a,model=ARMS[a],fold=f,seed=s,rx=rx,correct_count=n,packet_count=d,accuracy_pct=100*n/d,evaluation_session=SESSIONS['matched']) for (a,f,s,rx),(n,d) in sorted(groups.items())]
    table('fig06/per_rx_per_seed.csv',rows,'90 receiver rows aggregated from the 900 frozen TX x RX count rows.', ['fig06_tx_rx_counts'])
    fit=[];summary={r['arm']:r for r in values['structure']['summary']}
    for a in ('P0','LP','H0'):
        for i,(f,s) in enumerate((f,s) for f in (0,1) for s in (201,202,203)):
            acc=summary[a]['fit_accuracies_pct'][i]
            close(np.mean([r['accuracy_pct'] for r in rows if (r['arm'],r['fold'],r['seed'])==(a,f,s)]),acc)
            fit.append(dict(arm=a,model=ARMS[a],fold=f,seed=s,accuracy_pct=acc,evaluation_session=SESSIONS['matched']))
    table('fig06/six_complete_paired_fits.csv',fit,'All 18 model-fit means, paired by fold and seed.', ['structure','fig06_tx_rx_counts'])
    wide=[]
    for i,(f,s) in enumerate((f,s) for f in (0,1) for s in (201,202,203)):
        r=dict(fold=f,seed=s)
        r.update({a+'_accuracy_pct':summary[a]['fit_accuracies_pct'][i] for a in ('P0','LP','H0')})
        r['H0_minus_LP_pp']=r['H0_accuracy_pct']-r['LP_accuracy_pct'];r['LP_minus_P0_pp']=r['LP_accuracy_pct']-r['P0_accuracy_pct'];wide.append(r)
    table('fig06/paired_fit_wide.csv',wide,'Wide table for paired visual design; no seeds omitted.', ['structure'])
    comparisons=[]
    for r in values['structure']['paired_comparisons']:
        comparisons.append(dict(a=r['a'],b=r['b'],mean_delta_pp=r['mean_delta_pp'],ci95_low_pp=r['conditional_rx_ci95_pp'][0],ci95_high_pp=r['conditional_rx_ci95_pp'][1],fit_deltas_pp=r['fit_deltas_pp'],fold_deltas_pp=r['fold_deltas_pp'],positive_fit_pairs=r['positive_fit_pairs']))
        for i,x in enumerate(r['fit_deltas_pp']):close(x,summary[r['a']]['fit_accuracies_pct'][i]-summary[r['b']]['fit_accuracies_pct'][i])
    table('fig06/frozen_paired_contrasts.csv',comparisons,'Intervals copied from frozen results, not re-estimated.', ['structure'])
    CHECKS['fig06_receiver_rows']=90;CHECKS['fig06_paired_fits']=6

def figure7(values,extra):
    table('fig07/kernel_and_normalization_arms.csv',values['kernel_controls']['arms'],'All frozen kernel/normalization means for both stored roles.', ['kernel_controls'],{'acc':'percent (0-100)','macro_f1':'percent (0-100)','worst_rx_acc':'percent (0-100)'})
    table('fig07/kernel_and_normalization_contrasts.csv',values['kernel_controls']['contrasts'],'All contrasts and conditional CI endpoints exactly as recorded. Current Fig.7(a) uses role=dev_val.', ['kernel_controls'])
    configurations={'H0':(1,1),'LA':(1,0),'H2':(0,1),'H2_LA':(0,0)}
    cells=[];fits=[];effects=[]
    for role,key in [('Dev','dev_summary'),('Source','source_summary')]:
        for r in values['factorial']['A'][key]:
            if r['arm'] not in configurations:continue
            bn,gelu=configurations[r['arm']]
            cells.append(dict(role=role,arm=r['arm'],BN=bn,GELU=gelu,accuracy_pct=r['accuracy_pct'],fit_sd_pp=r['fit_sd_pp'],macro_f1_pct=r['macro_f1_pct'],CE=r['CE'],worst_rx=r['worst_rx'],worst_rx_accuracy_pct=r['worst_rx_accuracy_pct']))
            for i,(f,s) in enumerate((f,s) for f in (0,1) for s in (201,202,203)):
                fits.append(dict(role=role,arm=r['arm'],BN=bn,GELU=gelu,fold=f,seed=s,accuracy_pct=r['fit_accuracies_pct'][i]))
    a=values['factorial']['A']
    for name,r in [('primary_interaction',a['primary_interaction']),('source_interaction',a['source_interaction'])]+[(x['name'],x) for x in a['secondary']]:
        effects.append(dict(name=name,weights=r['weights'],mean_delta_pp=r['mean_delta_pp'],ci95_low_pp=r['conditional_rx_ci95_pp'][0],ci95_high_pp=r['conditional_rx_ci95_pp'][1],fit_deltas_pp=r['fit_deltas_pp'],fold_deltas_pp=r['fold_deltas_pp'],per_rx_delta_pp=r['per_rx_delta_pp']))
    byarm={r['arm']:r['accuracy_pct'] for r in cells if r['role']=='Dev'}
    close((byarm['H0']-byarm['LA'])-(byarm['H2']-byarm['H2_LA']),a['primary_interaction']['mean_delta_pp'])
    table('fig07/bn_gelu_four_cells.csv',cells,'Actual frozen means, not reconstructed from rounded manuscript effects. BN and GELU concern the three intermediate HStem stages only.', ['factorial'])
    table('fig07/bn_gelu_six_fit_cells.csv',fits,'All four configurations x six fits x two roles.', ['factorial'])
    table('fig07/bn_gelu_contrasts_and_interaction.csv',effects,'Primary difference-in-differences and all secondary/source effects, including frozen conditional intervals.', ['factorial'])
    receiver={}
    for r in extra['fig07_factorial_tx_rx']:
        k=(r['role'],r['arm'],int(r['fold']),int(r['seed']),r['rx'])
        val=float(r['RX_accuracy'])
        if k in receiver:close(receiver[k],val)
        receiver[k]=val
    table('fig07/all_factorial_receiver_seed_rows.csv',[dict(role=k[0],arm=k[1],fold=k[2],seed=k[3],rx=k[4],accuracy_pct=100*v) for k,v in sorted(receiver.items())], 'All five archived arms, including Long-Patch context; no duplicated TX rows.', ['fig07_factorial_tx_rx'])
    for r in fits:
        vals=[100*v for k,v in receiver.items() if k[:4]==(r['role'],r['arm'],r['fold'],r['seed'])]
        assert len(vals)==5;close(np.mean(vals),r['accuracy_pct'])
    CHECKS['fig07_four_cell_dev_means_pct']=byarm
    CHECKS['fig07_interaction_pp']=a['primary_interaction']['mean_delta_pp']

def figure8(values,protocol):
    raw=values['geometry']['geometry'];assert len(raw)==72
    table('fig08/geometry_all_model_fit_layers.csv',raw,'All four models x six fits x three registered layer taps; all original scatter terms, Jw and Jc retained.', ['geometry'])
    metrics=['between_tx','conditional_rx','within_tx_rx','total','tx_to_rx_centroid_ratio','tx_to_within_class_ratio','tx_fraction','rx_fraction']
    means=[]
    for arm in ('P0','S1','H1','H0'):
        for layer in ('tokens','pre_mha','final'):
            subset=[r for r in raw if (r['arm'],r['layer'])==(arm,layer)];assert len(subset)==6
            means.append(dict(arm=arm,model=ARMS[arm],layer=layer,n_fits=6,**{k:float(np.mean([r[k] for r in subset])) for k in metrics}))
    table('fig08/current_plotted_layer_means.csv',means,'The existing three upper panels average these same six fits, without selecting curves.', ['geometry'])
    points=[];centroids=[];proof=[];worst_centroid_error=0
    refs=json.loads((HERE/'figure_data/pca_hstem_f0_s201.json').read_text(encoding='utf-8'))
    store('fig08/current_frozen_hstem_centroids.json',(HERE/'figure_data/pca_hstem_f0_s201.json').read_bytes(),{'workspace_path':'publication/tifs_hstem/figure_data/pca_hstem_f0_s201.json'})
    grouped_labels={};geometry_error=0.0
    spec=importlib.util.spec_from_file_location('handoff_frozen_geometry',ROOT/'25-tifs-integration/geometry_stats.py')
    geometry_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry_module)
    for record in values['pca']['rows']:
        arm,f,s=record['arm'],record['fold'],record['seed'];identity=f'{arm}_f{f}_s{s}'
        source=FEATURE_ROOT/f'{identity}.npz';payload=source.read_bytes()
        assert digest(payload)==record['feature_sha256'],source
        store(f'fig08/frozen_features/{identity}.npz',payload,{'absolute_path':str(source),'expected_feature_sha256':record['feature_sha256'],'source_id':'pca'})
        with np.load(io.BytesIO(payload),allow_pickle=False) as data:
            z=data['final'].astype(float);tx=data['y'].copy();rx=data['rx'].copy();original=data['rows'].copy()
            shapes={k:list(data[k].shape) for k in data.files}
            for layer in ('tokens','pre_mha','final'):
                measured=geometry_module.geometry(data[layer],tx,rx)
                expected=next(r for r in raw if (r['arm'],r['fold'],r['seed'],r['layer'])==(arm,f,s,layer))
                for metric in metrics:
                    error=abs(measured[metric]-expected[metric]);geometry_error=max(geometry_error,error)
                    close(measured[metric],expected[metric],1e-10)
        assert z.shape==(2000,64)
        key=(f,s);label_bytes=tx.tobytes()+rx.tobytes()+original.tobytes()
        if key in grouped_labels:assert grouped_labels[key]==label_bytes
        grouped_labels[key]=label_bytes
        z/=np.linalg.norm(z,axis=1,keepdims=True);mean=z.mean(axis=0);z-=mean
        eigenvalues,eigenvectors=np.linalg.eigh(z.T@z);order=np.argsort(eigenvalues)[::-1][:2]
        basis=eigenvectors[:,order].copy()
        for column in basis.T:
            if column[np.argmax(np.abs(column))]<0:column*=-1
        coords=z@basis;explained=float(eigenvalues[order].sum()/eigenvalues.sum())
        close(explained,record['pc12_explained_variance'],1e-10)
        rx_names=protocol['folds'][f]['source']
        for i,(x,y) in enumerate(coords):
            points.append(dict(arm=arm,fold=f,seed=s,feature_row_index=i,original_cache_row=int(original[i]),tx_raw_id=int(tx[i])+31,rx_index=int(rx[i]),rx=rx_names[int(rx[i])],pc1=float(x),pc2=float(y),feature_sha256=record['feature_sha256']))
        for t in range(10):
            for r in range(5):
                chosen=(tx==t)&(rx==r);assert chosen.sum()==40
                x,y=coords[chosen].mean(axis=0)
                centroids.append(dict(arm=arm,fold=f,seed=s,tx_raw_id=t+31,rx_index=r,rx=rx_names[r],packet_count=40,pc1=float(x),pc2=float(y),feature_sha256=record['feature_sha256']))
                if (arm,f,s)==('H0',0,201):
                    previous=next(v for v in refs['centroids'] if (v['tx'],v['rx_index'])==(t+31,r))
                    worst_centroid_error=max(worst_centroid_error,abs(float(x)-previous['pc1']),abs(float(y)-previous['pc2']))
        proof.append(dict(**record,model=ARMS[arm],feature_shapes=shapes,exported_packet_coordinates=2000,exported_centroids=50))
        dump(f'fig08/pca_parameters/{identity}.json',dict(arm=arm,fold=f,seed=s,normalization='L2 per packet, then mean center',normalization_epsilon='none needed: all norms are nonzero',mean_normalized_embedding=mean.tolist(),basis_64x2=basis.tolist(),eigenvalues=eigenvalues.tolist(),explained_variance_fraction=explained,feature_sha256=record['feature_sha256'],sign_rule='largest absolute loading in each eigenvector is positive'))
    assert len(points)==48000 and len(centroids)==1200 and worst_centroid_error<=5.1e-9
    table('fig08/pca_packet_coordinates_all24.csv',points,'All packet coordinates from 24 hash-verified existing source-validation feature archives; original PCA rule only.', ['pca','protocol'])
    table('fig08/pca_tx_rx_centroids_all24.csv',centroids,'All 50 TX x RX centroids for each of 24 cohorts. Independent coordinate systems: do not compare distances between models.', ['pca','protocol'])
    dump('fig08/feature_and_projection_provenance.json',proof)
    CHECKS.update(fig08_frozen_feature_files=24,fig08_geometry_rows=72,fig08_geometry_max_error_rechecked_from_features=geometry_error,fig08_pca_packet_rows=len(points),fig08_pca_centroids=len(centroids),main_pca_centroid_max_error_vs_frozen_json=worst_centroid_error)

def copy_existing():
    for p in HERE.glob('*.py'):
        store('code/current/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    for filename in ['paper_style.py','SCHEMATIC_EVIDENCE.json','FIGURE_STYLE.md','EVIDENCE_SOURCES.json','REPRODUCTION.md']:
        p=HERE/filename
        if p.exists():store('code/current/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    for pattern in ['*.tex','*.bib']:
        for p in HERE.glob(pattern):store('manuscript/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    for p in (HERE/'tables').glob('*.tex'):store('manuscript/tables/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    for p in (HERE/'figures').iterdir():
        if p.suffix not in ('.svg','.pdf'):continue
        store('manuscript/figures/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    for p in (HERE/'figure_data').iterdir():
        if p.is_file():store('code/current/figure_data/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    for p in (HERE/'output/pdf').glob('*.pdf'):
        if 'page_comparison' not in p.name:store('manuscript/'+p.name,p.read_bytes(),{'workspace_path':p.relative_to(ROOT).as_posix()})
    code_paths=['lib/xa/models3.py','lib/xa/models2.py','lib/xa/frontends.py',
      'lib/legacy_rfhstu/cnn_stem.py','lib/legacy_rfhstu/features.py','lib/legacy_rfhstu/models.py',
      '13-mixer-cfo-mechanisms/models.py','15-hstem-attribution/s15_models.py','21-hstem-mechanisms/s21_models.py',
      '22-mechanism-closure/s22_models.py','26-long-patch-control/s26_models.py',
      '25-tifs-integration/paper_assets.py','25-tifs-integration/geometry_stats.py','25-tifs-integration/source_geometry.py',
      '26-long-patch-control/paper_revision.py','research/s42_lora_baselines/report.py','research/s42_lora_baselines/cost_compare.py',
      'research/s42_lora_baselines/triad_fig5.py','research/s43_gul_federated/cost_compare.py']
    for rel in code_paths:
        p=ROOT/rel
        if p.exists():store('code/reference_sources/'+rel,p.read_bytes(),{'workspace_path':rel})
    # The factorial source is in a different historical commit. Copy its entire
    # Python/config source set from that revision without importing a training API.
    commit=SOURCES['factorial']['commit']
    names=git_bytes('ls-tree','-r','--name-only',commit,'28ac-mechanism-training').decode().splitlines()
    for rel in names:
        if rel.endswith('.py') or Path(rel).name in ('registration.json','PLAN.json','ARCHITECTURE.json'):
            b=git_bytes('show',f'{commit}:{rel}');store('code/reference_sources/'+rel,b,{'commit':commit,'path':rel})
    SOURCES['current_manuscript']={'workspace_path':'publication/tifs_hstem/main.tex','handoff_path':'manuscript/main.tex','sha256':filehash(HERE/'main.tex')}
    SOURCES['current_model_sources']={'scope':'exact copied model definitions; source location/hash is in each MANIFEST entry',
      'handoff_paths':[k for k in FILES if k.startswith('code/reference_sources/') and (k.endswith('_models.py') or '/lib/' in k or k.endswith('/models.py'))]}

def documentation(protocol,original_hashes):
    index=[]
    input_map={1:['fig01_03/network.json','fig01_03/exact_manuscript_method.tex'],2:['fig01_03/layers_and_tensors.csv','fig01_03/network.json'],3:['fig01_03/matched_tokenizer_layers.csv','fig01_03/nominal_token_supports.csv','fig06/six_complete_paired_fits.csv'],
      4:['fig04/per_rx_per_method_per_seed.csv'],5:['fig05/current_plotted_points.csv','fig05/cost_measurements.csv','fig05/latency_samples.csv'],6:['fig06/six_complete_paired_fits.csv','fig06/per_rx_per_seed.csv','fig06/frozen_paired_contrasts.csv'],7:['fig07/kernel_and_normalization_contrasts.csv','fig07/bn_gelu_four_cells.csv','fig07/bn_gelu_contrasts_and_interaction.csv'],8:['fig08/geometry_all_model_fit_layers.csv','fig08/pca_tx_rx_centroids_all24.csv','fig08/frozen_features/']}
    for number,(stem,title) in enumerate(FIGURES,1):
        index.append(dict(figure=number,title=title,current_pdf=f'manuscript/figures/{stem}.pdf',current_svg=f'manuscript/figures/{stem}.svg',inputs=input_map[number],protocol='analytic architecture' if number<=3 else SESSIONS['native' if number in (4,5) else 'matched' if number==6 else 'factorial' if number==7 else 'geometry']))
    dump('FIGURE_INDEX.json',index)
    table('FIGURE_INDEX.csv',index,'Current figure-to-source mapping, including exact current vector names.', ['current_manuscript'])
    dump('DATA_DICTIONARY.json',TABLES)
    dump('SOURCE_LEDGER.json',SOURCES)
    dump('PROTOCOLS.json',dict(frozen_protocol=protocol,seeds=[201,202,203],session_definitions=SESSIONS,
      units={'accuracy_pct':'percent; fraction x100','difference_pp':'absolute percentage-point difference','latency_ms':'milliseconds','throughput':'batch_size*1000/p50_ms in packets/s','memory_MiB':'peak live PyTorch allocation bytes / 2^20; not total process/device memory','Jw':'between_tx/(conditional_rx+within_tx_rx+1e-12)','Jc':'between_tx/(conditional_rx+1e-12)','conditional_rx':'mean squared RX-cell centroid distance to its TX centroid after per-packet L2 normalization'},
      intervals='Frozen conditional 95% receiver-bootstrap intervals over the observed receiver cohort and selected fits; not six-fit SD, not new-receiver population intervals.',
      figure7_roles={'kernel_controls':'S22 role=dev_val is the current Fig.7(a). Legacy confirm rows are supplied for completeness and retain their stored role and receiver counts.',
                     'factorial':'S28AC A role=Dev is current Fig.7(b); Source is checkpoint-selection source validation. LP is an archived contextual arm, not a BN-GELU factorial cell.'},
      aggregation='Receiver-equal; average 3 seeds per receiver, then 10 receivers. Matched fold/seed fit averages its 5 held receivers.',
      missing='Blank throughput for Shen-CE in current shared session is unavailable, not zero.',
      PCA='Each of 24 model/fit coordinate systems is fitted independently using the registered fixed source cohort. Cross-model coordinate distances are not comparable.',
      no_retraining_no_selection='No new training, checkpoint selection, seed choice, waveform reads or model inference. PCA arithmetic only re-exports the original rule from hash-verified frozen features.'))
    note('README.zh-CN.txt','''TIFS 绘图交接包

本轮只导出冻结证据和现有图稿，没有重新绘图、训练、推断、挑选种子或修改主稿。
先读 FIGURE_INDEX.json / .csv，然后根据图号进入 fig01_03、fig04 ... fig08。
所有原始数值来源副本在 raw_evidence/，每个来源的 Git 提交、原始路径和 SHA-256 见 SOURCE_LEDGER.json。
派生 CSV 的字段、单位、行数及来源见 DATA_DICTIONARY.json；协议细节见 PROTOCOLS.json。

1. fig01_03：真实结构、所有阶段张量、卷积参数、padding、名义支持和计算方向；公式为原稿 LaTeX 原文。
2. fig04：120 条 Native 逐 RX/方法/种子数据，另有现行绘图均值和六组 fit 均值。4 方法、10 RX、3 种子全部保留。
3. fig05：Native 准确率、完整参数、batch1/128 延迟和吞吐、原始计时样本、显存。S43 当前会话和早期 S42 会话分列，不能混拼。Shen-CE 未测共享会话吞吐留空，不能补成 0。
4. fig06：Patch-Lite、Long-Patch、HStem 共 18 条完整 fit 均值和 90 条逐 RX/种子记录；六组配对和冻结条件区间保留。
5. fig07：全部核/归一化消融均值与条件区间、BN×GELU 四格原始均值、每组种子数据和交互效应。四格直接来自冻结 JSON，不从论文中的四舍五入差值恢复。
6. fig08：全部 72 条逐层几何记录（4 模型×6 fits×3 层）；24 份 SHA-256 核对的原始 NPZ；原规则的 48,000 个包坐标和 1,200 个 TX×RX 质心。保留 Jw、Jc 和条件 RX scatter。当前主图使用的 50 个 HStem 质心 JSON 原样复制。
   PCA 坐标从已有特征按原来的 L2 归一化、均值中心化、eigh 和符号规则重新导出；这不是新特征提取。每个模型独立 PCA；不能跨模型直接比较坐标距离，不得人为移动或拉开类别。
7. code/current：当前全部绘图/构图/导出源码；code/reference_sources：网络实现和历史指标/PCA代码，仅供阅读，不要执行其中的训练或推断入口。
8. manuscript：当前 12 页主稿、LaTeX、原始矢量插图、补充材料。图形风格由用户确认后再替换；此包不授权自动重画或重新设计。

核验：运行 python VERIFY_HANDOFF.py 验证压缩包内全部文件 SHA-256，不绘图、不读原始 IQ、不运行模型。
读取原有绘图程序使用的完整数据字典：从 LOAD_FROZEN_DATA.py 导入 read_inputs，无需研究仓库 Git 历史。
VALIDATION.json 记录导出时的行数、冻结均值核对、PCA 一致性、主稿页数和现有工作区未变化检查。
未添加统计误差条：缺少冻结单元格区间时，CSV 不以 SD/SE 或重复数伪造 CI。所有原始置信区间只从证据复制。

后续协作：ChatGPT 提供 SVG/PDF 与可复现代码，用户确认设计；Codex 核对冻结数据、图注、替换 LaTeX 并保持 12 页。不要自行改变已确认图形风格。
''')
    note('LOAD_FROZEN_DATA.py','''"""Read the original plot-input dictionaries offline; no plots or model I/O."""
import csv,hashlib,io,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read_inputs():
    origins=json.loads((ROOT/'code/current/EVIDENCE_SOURCES.json').read_text(encoding='utf-8'))
    values={}
    for key,origin in origins.items():
        extension=Path(origin['path']).suffix
        payload=(ROOT/'raw_evidence'/(key+extension)).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==origin['sha256'],key
        values[key]=(list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
                     if extension=='.csv' else json.loads(payload))
    return values,origins
if __name__=='__main__':
    values,origins=read_inputs()
    print('Loaded',len(values),'frozen input dictionaries. No figures generated.')
''')
    note('DEPENDENCIES.txt',f'Export runtime: Python {platform.python_version()}, NumPy {np.__version__}, PyMuPDF {pymupdf.VersionBind}.\nThe integrity verifier uses Python standard library only.\nOriginal plotting code additionally uses matplotlib, Pillow, Inkscape, Poppler and TeX Live/IEEEtran.\n')
    # Copying this verifier into the archive lets another environment check it
    # without access to the research repository or the frozen models.
    note('VERIFY_HANDOFF.py','''"""Verify packaged file integrity only; no figure generation or inference."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
for rel,record in manifest['files'].items():
    p=root/rel
    assert p.is_file(),rel
    assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],rel
print('PASS:',len(manifest['files']),'files; all SHA-256 values match.')
''')
    CHECKS['new_training_runs']=0;CHECKS['new_model_inference_runs']=0;CHECKS['new_plot_generations']=0
    CHECKS['new_raw_iq_reads']=0;CHECKS['new_seed_or_checkpoint_selections']=0
    CHECKS['main_manuscript_pages']=len(pymupdf.open(HERE/'output/pdf/hstem_tifs_manuscript.pdf'))
    assert CHECKS['main_manuscript_pages']==12
    CHECKS['existing_workspace_files_unchanged']=all(filehash(ROOT/p)==h for p,h in original_hashes.items())
    assert CHECKS['existing_workspace_files_unchanged']
    CHECKS['main_manuscript_sha256']=filehash(HERE/'output/pdf/hstem_tifs_manuscript.pdf')
    dump('VALIDATION.json',CHECKS)
    dump('WORKSPACE_STATE.json',dict(root=str(ROOT),head=git_bytes('rev-parse','HEAD').decode().strip(),
      existing_files_sha256=original_hashes,status_before_handoff=git_bytes('status','--short','--untracked-files=no').decode('utf-8',errors='replace')))

def main():
    if DEST.exists() and not (DEST/'.handoff_export_marker').exists():raise FileExistsError(f'Unowned handoff directory: {DEST}')
    DEST.mkdir(exist_ok=True);(DEST/'.handoff_export_marker').write_text('Frozen figure data handoff exporter\n',encoding='utf-8')
    protected=[p for p in HERE.rglob('*') if p.is_file() and not any(v in p.parts for v in ('tmp','__pycache__','reconstruction')) and p.suffix in ('.py','.tex','.bib','.json','.svg','.pdf')]
    original_hashes={p.relative_to(ROOT).as_posix():filehash(p) for p in protected}
    values,origins=read_inputs()
    extra,protocol=source_inventory(values,origins)
    architecture(values,protocol);figure4(values,extra);figure5(values);figure6(values,extra);figure7(values,extra)
    print('Figures 1-7 exported and frozen means checked.',flush=True)
    figure8(values,protocol)
    print('All 24 frozen feature hashes and PCA projections checked.',flush=True)
    copy_existing();documentation(protocol,original_hashes)
    manifest={}
    for p in sorted(DEST.rglob('*')):
        if p.is_file() and p.name!='MANIFEST.json':
            rel=p.relative_to(DEST).as_posix();manifest[rel]=dict(size_bytes=p.stat().st_size,sha256=filehash(p),**FILES.get(rel,{'kind':'export_marker'}))
    dump('MANIFEST.json',dict(format_version=1,date='2026-11-30',files=manifest,table_count=len(TABLES),source_count=len(SOURCES)))
    subprocess.run([sys.executable,str(DEST/'VERIFY_HANDOFF.py')],check=True)
    archive=ROOT/'FIGURE_HANDOFF.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():z.write(p,Path('FIGURE_HANDOFF')/p.relative_to(DEST))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for rel,record in manifest.items():assert digest(z.read('FIGURE_HANDOFF/'+rel))==record['sha256']
    sidecar=archive.with_suffix('.zip.sha256')
    sidecar.write_text(filehash(archive)+'  FIGURE_HANDOFF.zip\n',encoding='ascii')
    assert all(filehash(ROOT/p)==h for p,h in original_hashes.items())
    print(json.dumps(dict(archive=str(archive),size_MiB=archive.stat().st_size/2**20,files=len(manifest)+1,tables=len(TABLES),sources=len(SOURCES),checks=CHECKS),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
