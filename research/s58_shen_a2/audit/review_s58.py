"""CPU-only completion review and final evidence package; no new inference."""
from pathlib import Path
from hashlib import file_digest
from zipfile import ZipFile,ZIP_DEFLATED
from datetime import datetime
import json,subprocess
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OUT=HERE/'results'
AUDIT=HERE/'audit'
RUNS=Path('D:/crossatten/.execution-s58/runs')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def write(p,value):Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def review():
    status=read(HERE/'evidence/S58_EXECUTION_STATUS.json');assert status['status']=='COMPLETE'
    reg=read(HERE/'evidence/S58_REGISTRATION.json');seal=read(HERE/'evidence/S58_FIT_SEAL.json')
    verification=read(OUT/'S58_VERIFICATION.json');assert verification['status']=='VERIFIED'
    for item in seal['fits']:
        p=RUNS/item['job']['id'];assert read(p/'result.json')==item
        assert item['epochs_completed']==200 and item['updates']==25000
        for name,h in item['sealed_sha256'].items():assert sha(p/name)==h
        f=pd.read_csv(p/'history.csv');assert len(f)==200 and np.array_equal(f['update'],125*np.arange(1,201))
        assert np.isfinite(f[['training_view_CE','source_RX_equal_CE','source_accuracy_pct','learning_rate']].to_numpy()).all()
    rx=pd.read_csv(OUT/'S58_RX_METRICS.csv').groupby(['rx','arm']).accuracy_pct.mean().unstack()
    rx['A2_minus_A_pp']=rx.A2-rx.A_original;rx.to_csv(AUDIT/'S58_RX_COMPARISON.csv')
    tx=pd.read_csv(OUT/'S58_TX_RX_METRICS.csv').groupby(['physical_TX','arm']).recall_pct.mean().unstack()
    tx['A2_minus_A_pp']=tx.A2-tx.A_original;tx.to_csv(AUDIT/'S58_TX_COMPARISON.csv')
    source=pd.read_csv(OUT/'S58_SOURCE_SELECTION.csv');confusions=read(OUT/'S58_CONFUSIONS.json')['pooled']
    counts={k:dict(decisions=int(np.asarray(v).sum()),correct=int(np.trace(v)),errors=int(np.asarray(v).sum()-np.trace(v))) for k,v in confusions.items()}
    reduction=1-counts['A2']['errors']/counts['A_original']['errors']
    elapsed=(datetime.fromisoformat(status['updated_at'])-datetime.fromisoformat(status['started_at'])).total_seconds()
    write(AUDIT/'S58_COMPLETION_REVIEW.json',dict(status='VERIFIED_COMPLETE',started_at=status['started_at'],completed_at=status['updated_at'],
        elapsed_seconds=elapsed,models=6,epochs=1200,optimizer_updates=150000,packet_decisions=120000,
        counts=counts,relative_error_reduction=reduction,improved_RX=int((rx.A2_minus_A_pp>0).sum()),
        improved_TX=int((tx.A2_minus_A_pp>0).sum()),selected_epoch_min=int(source.selected_epoch.min()),
        selected_epoch_max=int(source.selected_epoch.max()),source_accuracy_min_pct=float(source.source_accuracy_pct.min()),
        source_accuracy_max_pct=float(source.source_accuracy_pct.max()),new_training_or_inference=False,
        manuscript_modified=False,code_sha256=sha(Path(__file__))))
    lines=['# S58 完成复核与研究解读','',
        f'正式实验于{status["started_at"]}开始，{status["updated_at"]}完成，耗时约{elapsed/3600:.2f}小时。六次训练各完成200轮、25,000次更新，共1200轮、150,000更新；12份新旧配对预测、120,000次分类判定已通过原始ID/标签/RX/行号核验。','',
        '**A2平均准确率98.628%，相对原A同精度复评97.333%提高1.295pp；六组配对及十台RX均值全部改善。** 条件RX95%区间[+0.997,+1.622]pp。最差RX仍是pluto_1，从93.683%提高到96.050%，改善2.367pp。','',
        f'每方案60,000次固定模型评价中，错误由{counts["A_original"]["errors"]}降至{counts["A2"]["errors"]}，相对减少{100*reduction:.2f}%。这些是重复模型对固定包的判定，不是60,000次独立物理采集。','',
        '## 逐RX（三种子均值）','',
        '| RX | 原A % | A2 % | 增益pp |','| --- | ---: | ---: | ---: |']
    for name,r in rx.iterrows():lines.append(f'| {name} | {r.A_original:.3f} | {r.A2:.3f} | {r.A2_minus_A_pp:+.3f} |')
    lines+=['','## 逐TX召回率（完整汇总）','',
        '| TX | 原A % | A2 % | 增益pp |','| ---: | ---: | ---: | ---: |']
    for name,r in tx.iterrows():lines.append(f'| {name} | {r.A_original:.3f} | {r.A2:.3f} | {r.A2_minus_A_pp:+.3f} |')
    lines+=['','9/10个TX召回率提高，TX39由97.950%降到97.367%（−0.583pp），没有删除不利类别。','',
        '## 源域收敛与科研含义','',
        '六组所选epoch为196/197/198/200/170/182，源验证准确率98.300%–99.300%。这轮恢复了较高的源验证表现与Dev准确率，支持原HStem在Shen任务上能够有效训练；此前短预算W0失败不能据此否定该结构。','',
        '当前比较支持整套LoRa A2配方在原Shen历史Dev上的有效性。它不能分离CFO、相位、Channel、双视图联合BN及训练数值模式各自的贡献，也不能单凭所选epoch较晚证明200轮是唯一原因。','',
        'A2与原A的优化器更新数及原包曝光相同，A2每步包含两个增强视图，前向/反向计算并未严格匹配。A2训练沿用S53双TF32关闭；原A历史训练允许cuDNN TF32，而共同评价采用双TF32关闭，原97.335%历史记录保持不变。','',
        '当前只训练HStem，没有将A2同步用于FR和Long-Patch，因此不能把旧配方下的结构增益与新98.628%拼接成同一受控实验。后续若做结构结论，需要单独登记共同A2的控制模型；本轮未启动这些训练。','',
        '全部六组封存后才评价Dev；Dev为历史开发RX，条件区间不代表新接收机总体的无条件保证。Confirm四台、六台受保护RX均未读取。W0的24格草案、论文正文及已确认插图均未改动。']
    (AUDIT/'S58_COMPLETION_REVIEW.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')

def package():
    initial=Path('D:/crossatten/outputs/S58_RESULTS.zip');target=Path('D:/crossatten/outputs/S58_RESULTS_REVIEWED.zip')
    assert not target.exists();assert sha(initial)==initial.with_suffix('.zip.sha256').read_text().split()[0]
    local={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':local['research/'+p.relative_to(HERE).as_posix()]=p
    manifest=dict(status='COMPLETE_REVIEWED',new_fits=6,optimizer_updates=150000,raw_IQ_included=False,
        original_archive_sha256=sha(initial),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=[])
    with ZipFile(initial) as original,ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        previous=json.loads(original.read('S58_RESULTS/PACKAGE_MANIFEST.json'))
        for item in previous['files']:
            if item['path'] in local:continue
            payload=original.read('S58_RESULTS/'+item['path'])
            from hashlib import sha256
            assert sha256(payload).hexdigest()==item['sha256']
            z.writestr('S58_RESULTS_REVIEWED/'+item['path'],payload);manifest['files'].append(item)
        for name,p in sorted(local.items()):
            z.write(p,'S58_RESULTS_REVIEWED/'+name);manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
        z.writestr('S58_RESULTS_REVIEWED/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        assert len(z.namelist())==len(manifest['files'])+1
        for item in manifest['files']:
            with z.open('S58_RESULTS_REVIEWED/'+item['path']) as f:assert file_digest(f,'sha256').hexdigest()==item['sha256']
    target.with_suffix('.zip.sha256').write_text(sha(target)+'  '+target.name+'\n',encoding='utf-8')
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=sha(target),verified_members=len(manifest['files'])),indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('review','package'));a=p.parse_args()
    review() if a.mode=='review' else package()
