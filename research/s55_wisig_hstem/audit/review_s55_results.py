"""Derive source, seed, fold and historical-reference tables from sealed S55."""
from pathlib import Path
from hashlib import file_digest
from datetime import datetime,timezone,timedelta
import json
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OUT=HERE/'audit'
RUNS=Path('D:/crossatten/.execution-s55/runs')
METHODS=['HStem-MHA','CM-LP-FR-MHA','Long-Patch-MHA']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()

def main():
    status=read(HERE/'evidence/S55_EXECUTION_STATUS.json');assert status['status']=='COMPLETE'
    seal=read(HERE/'evidence/S55_FIT_SEAL.json');assert len(seal['fits'])==72
    verification=read(HERE/'results/S55_VERIFICATION.json');assert verification['status']=='VERIFIED'
    run=pd.read_csv(HERE/'results/S55_RUN_METRICS.csv')
    rx=pd.read_csv(HERE/'results/S55_RX_METRICS.csv')
    summary=pd.read_csv(HERE/'results/S55_SUMMARY.csv')
    pairs=pd.read_csv(HERE/'results/S55_PAIRED_RX.csv')
    history=pd.read_csv(OUT/'S55_HISTORICAL_SUMMARY.csv')
    timing=pd.read_csv(OUT/'S55_TIMING_SUMMARY.csv')
    seeds=rx.groupby(['dataset','method','task','seed'],as_index=False)[['accuracy_pct','macro_f1_pct']].mean()
    folds=rx.groupby(['dataset','method','task','fold'],as_index=False)[['accuracy_pct','macro_f1_pct']].mean()
    seeds.to_csv(OUT/'S55_SEED_METRICS.csv',index=False);folds.to_csv(OUT/'S55_FOLD_METRICS.csv',index=False)
    fits=[]
    for item in seal['fits']:
        job=item['job'];folder=RUNS/job['id'];result=read(folder/'result.json');assert result==item
        for name,digest in item['sealed_sha256'].items():assert sha(folder/name)==digest
        f=pd.read_csv(folder/'history.csv');assert len(f)==40
        row=f[f.epoch==item['selected_epoch']].iloc[0]
        fits.append(dict(dataset=job['dataset'],method=job['method'],fold=job['fold'],seed=job['seed'],
            selected_epoch=item['selected_epoch'],source_packet_accuracy_pct=row.source_packet_accuracy_pct,
            source_rx_equal_ce=row.source_rx_equal_ce,updates=item['updates'],epochs=item['epochs_completed']))
    fit=pd.DataFrame(fits);fit.to_csv(OUT/'S55_SOURCE_SELECTION.csv',index=False)
    refs=[]
    for row in history.itertuples():
        ours=summary[(summary.dataset==row.dataset)&(summary.task==row.task)&(summary.method==METHODS[0])].iloc[0]
        refs.append(dict(dataset=row.dataset,task=row.task,historical_method=row.method,
            historical_accuracy_pct=row.rx_equal_accuracy_pct,HStem_accuracy_pct=ours.rx_equal_accuracy_pct,
            descriptive_difference_pp=ours.rx_equal_accuracy_pct-row.rx_equal_accuracy_pct,
            same_training_split_or_recipe=False,paired_seed_inference=False))
    pd.DataFrame(refs).to_csv(OUT/'S55_HISTORICAL_DESCRIPTIVE_DIFFERENCES.csv',index=False)
    lines=['# S55 完成核查与科研解读','',
        f'正式实验于北京时间{status["started_at"]}启动，{status["updated_at"]}完成训练、统一测试与初始结果包。72次训练、2880轮、455,400次更新；144份预测文件、1,384,587次逐包判定已通过标签、数据身份、RX/日期权限、logit与指标一致性核验。','',
        '**HStem在WiFi OFDM上获得了有竞争力的准确率，并超过已登记的CRD研发目标；等计算FR的比较结果接近，尚不能得出稳定优越的结论。** ManyRx CRD为90.277%，较FR高0.393pp；ManySig CRD为94.794%，较FR低0.097pp。ManyRx相对直接Long-Patch的+0.948pp条件RX区间不跨零；其余配对区间均跨零。','',
        '## 完整主指标','',
        '| 数据集 | 方法 | CR准确率 % | CRD准确率 % | CRD种子SD pp | CRD Macro-F1 % | CRD最差RX % |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for d in ('ManyRx','ManySig'):
        for m in METHODS:
            f=summary[(summary.dataset==d)&(summary.method==m)].set_index('task');r=f.loc['CRD']
            lines.append(f'| {d} | {m} | {f.loc["CR","rx_equal_accuracy_pct"]:.3f} | {r.rx_equal_accuracy_pct:.3f} | {r.seed_sd_pp:.3f} | {r.rx_equal_macro_f1_pct:.3f} | {r.worst_seed_averaged_rx_pct:.3f} |')
    lines+=['','CR仅跨RX，使用源训练日期；CRD同时跨RX与日期。均以RX等权汇总，每RX先保留三个固定种子的完整结果。最差RX指同一RX平均三种子后取最小，并非挑选单次最优。ManyRx与ManySig共享部分设备和信号，不作为两套独立采集系统。','',
        '## 配对结构证据','',
        '| 数据集 | 任务 | 比较对象 | HStem平均差值pp | 条件RX95%区间pp | 正向RX |',
        '| --- | --- | --- | ---: | --- | --- |']
    for r in pairs.itertuples():
        lines.append(f'| {r.dataset} | {r.task} | {r.comparator} | {r.mean_gain_pp:+.3f} | [{r.conditional_rx_ci_low_pp:+.3f}, {r.conditional_rx_ci_high_pp:+.3f}] | {r.positive_receivers}/{r.receivers} |')
    lines+=['','区间为固定三种子平均后按RX重采样10,000次，条件于当前历史接收机和固定训练模型；同折RX共享训练模型，区间不能解释为训练随机性或新接收机总体的无条件保证，也没有多重比较校正。','',
        '## CRD逐种子','',
        '| 数据集 | 种子 | HStem % | FR % | LP % |',
        '| --- | ---: | ---: | ---: | ---: |']
    for (d,s),f in seeds[seeds.task=='CRD'].groupby(['dataset','seed']):
        x=f.set_index('method').accuracy_pct
        lines.append(f'| {d} | {s} | {x[METHODS[0]]:.3f} | {x[METHODS[1]]:.3f} | {x[METHODS[2]]:.3f} |')
    lines+=['','## CRD逐折（三种子均值）','',
        '| 数据集 | 折 | HStem % | FR % | LP % |',
        '| --- | ---: | ---: | ---: | ---: |']
    for (d,s),f in folds[folds.task=='CRD'].groupby(['dataset','fold']):
        x=f.set_index('method').accuracy_pct
        lines.append(f'| {d} | {s} | {x[METHODS[0]]:.3f} | {x[METHODS[1]]:.3f} | {x[METHODS[2]]:.3f} |')
    lines+=['','ManyRx相对FR四折均值均为正，但仅2/3种子均值为正，且RX配对区间跨零。ManySig相对FR为2/4折、2/3种子均值为正，汇总略低。HStem两个子集的种子SD均小于FR，而LP的CRD种子SD更小，不主张HStem优于所有方法的训练稳定性。','',
        '## 困难接收机与源域学习','']
    for d in ('ManyRx','ManySig'):
        x=rx[(rx.dataset==d)&(rx.task=='CRD')].groupby(['method','rx']).accuracy_pct.mean()
        h=x.loc[METHODS[0]].sort_values();name=h.index[0]
        lines.append(f'- {d}最差HStem RX为{name}：HStem {h.iloc[0]:.3f}%，FR {x.loc[(METHODS[1],name)]:.3f}%，LP {x.loc[(METHODS[2],name)]:.3f}%。')
    for d in ('ManyRx','ManySig'):
        f=fit[fit.dataset==d]
        lines.append(f'- {d}全部36组源验证准确率最低{f.source_packet_accuracy_pct.min():.3f}%，没有观察到接近随机猜测的分类塌缩；HStem所选epoch范围{f[f.method==METHODS[0]].selected_epoch.min()}–{f[f.method==METHODS[0]].selected_epoch.max()}。')
    lines+=['','ManyRx最差接收机仍约72%，说明平均90%以上并不等于所有接收条件均可靠。ManySig最差RX较FR更好，但不能用最差RX改进替代平均差值的混合结果。','',
        '## 历史外部完整方法参考','',
        '原始数据、w0前100包与目标RX/日期覆盖已审计；种子、源训练/验证包划分、模型输入表示、训练预算、设备环境不同。以下为原配方历史复现的描述性参考，不能据均值差宣称同配方显著击败所有SOTA。FAN行遵循原源域登记选择，未按本轮目标结果筛选。','',
        '| 方法 | ManyRx CR % | ManyRx CRD % | ManySig CR % | ManySig CRD % |',
        '| --- | ---: | ---: | ---: | ---: |']
    for m in ('HStem-MHA','IB-RFF','FAN','WaveMLP','ASKNet'):
        table=summary[summary.method==m] if m==METHODS[0] else history[history.method==m]
        vals=table.set_index(['dataset','task']).rx_equal_accuracy_pct
        lines.append('| '+m+' | '+' | '.join(f'{vals.loc[(d,t)]:.3f}' for d in ('ManyRx','ManySig') for t in ('CR','CRD'))+' |')
    lines+=['','## 推理效率复核','',
        '原始顺序测量S55_INFERENCE.csv完整保留。由于几乎相同结构的两个分类头出现较大计时差异，另登记5组固定随机交错顺序的复核；每组合预热16次、计时120次，共600次，全部组与原始时长保留，不选最快组。该审计不读取或改变目标准确率，不更新任何权重。以下采用全部复核时长汇总。','',
        '| 数据集 | 方法 | B1 p50 / p95 ms | B128 p50 / p95 ms | B128包/秒 | B128峰值MiB |',
        '| --- | --- | --- | --- | ---: | ---: |']
    for d in ('ManyRx','ManySig'):
        for m in METHODS:
            f=timing[(timing.dataset==d)&(timing.method==m)].set_index('batch');a=f.loc[1];b=f.loc[128]
            lines.append(f'| {d} | {m} | {a.p50_ms:.3f} / {a.p95_ms:.3f} | {b.p50_ms:.3f} / {b.p95_ms:.3f} | {b.packets_per_second:,.0f} | {b.peak_mib:.3f} |')
    lines+=['','测试硬件RTX4060 Laptop，FP32、两个TF32开关均关闭；边界是GPU已驻留原始IQ至logits，包含FFT/相位前端，不含主机传输。当前测量HStem较FR的B128吞吐提高约8.6%–12.3%，PyTorch分配峰值显存减少约18.45%；与LP吞吐接近，显存略高。不能把LoRa上的2倍吞吐结论移植到WiSig。笔记本调度与GPU频率仍会影响计时，不作硬件无关承诺。','',
        '## 本轮支持的论文结论','',
        '已有短序列HStem实现可在WiFi OFDM数据上取得较高识别准确率，说明应用范围超出LoRa CSS。ManyRx对直接长投影的优势较明确；在等计算长投影对照下两者总体接近，渐进聚合的精度优势依赖数据条件。可报告HStem在ManySig困难接收机及相对FR显存上的折中，保留所有相反和不显著结果。','',
        '本轮没有进行目标准确率驱动调参、追加种子或训练。当前TIFS主稿保持原版本，S54待原始数据就绪后单独核验；六台受保护Shen RX未在本轮读取。']
    (OUT/'S55_RESULT_REVIEW.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    review=dict(status='REVIEWED',reviewed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        stages=72,epochs=int(fit.epochs.sum()),updates=int(fit.updates.sum()),original_verification=verification,
        registration_sha256=sha(HERE/'evidence/S55_REGISTRATION.json'),
        inference_original_sha256=sha(HERE/'results/S55_INFERENCE.csv'),timing_review_sha256=sha(OUT/'S55_TIMING_REVIEW.json'),
        target_rerun_or_retraining=False,manuscript_modified=False)
    (OUT/'S55_RESULT_REVIEW.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(review,indent=2))

if __name__=='__main__':main()
