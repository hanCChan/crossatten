"""Count external methods from archived results, keeping internal controls separate."""
from pathlib import Path
import csv,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    sources=[ROOT/'publication/tifs_hstem/tables/external.tex',
        ROOT/'research/s53_shen_tifs2022/results/S53_SUMMARY.csv',
        ROOT/'research/s55_wisig_hstem/audit/S55_HISTORICAL_SUMMARY.csv',
        ROOT/'research/s59_cross_hardware/results/S59_PER_FIT.csv']
    # S53's exact summary filename is discovered rather than silently assuming it exists.
    if not sources[1].exists():sources[1]=ROOT/'research/s53_shen_tifs2022/S53_RESULTS.zh-CN.md'
    for p in sources:assert p.is_file(),str(p)
    rows=[dict(dataset='Shen TMC 2024',completed_external_methods='Ma Spec+Siamese;Shen-CE;Shen-DANN;FAN;IB-RFF;ASKNet',
        completed_external_configurations=6,planned_additions='',scope='Shen CE/DANN are two configurations of one paper; Gul federated pilot excluded; A2 HStem vs historical native methods is not a same-recipe ablation',evidence=str(sources[0].relative_to(ROOT))),
        dict(dataset='Shen TIFS 2022',completed_external_methods='Ma Spec+Siamese;Shen-CIS-CE;FAN;IB-RFF;WaveMLP-adapted',
        completed_external_configurations=5,planned_additions='',scope='S53 local fits complete; several source optimization failures retained; ASKNet excluded',evidence=str(sources[1].relative_to(ROOT)))]
    hist=list(csv.DictReader(sources[2].open(encoding='utf-8')))
    for subset in ('ManyRx','ManySig'):
        methods=sorted({r['method'] for r in hist if r['dataset']==subset})
        assert methods==['ASKNet','FAN','IB-RFF','WaveMLP']
        rows.append(dict(dataset='WiSig '+subset,completed_external_methods=';'.join(methods),completed_external_configurations=len(methods),
            planned_additions='',scope='Audited historical native references; source split seeds differ from S55; CR and CRD reuse weights; subsets overlap',evidence=str(sources[2].relative_to(ROOT))))
    federated=list(csv.DictReader(sources[3].open(encoding='utf-8')))
    assert len(federated)==24 and {r['arm'] for r in federated}=={'HStem-MHA','CM-LP-FR-MHA','Long-Patch-MHA','Shen-CE-common-band'}
    completed=['Shen-CE-common-band'];seal=ROOT/'research/s60_external/results/EVALUATION_SEAL.json'
    if seal.exists():
        record=json.loads(seal.read_text(encoding='utf-8'))
        for file,h in record['files_sha256'].items():assert hashlib.sha256((seal.parent/file).read_bytes()).hexdigest()==h
        assert len(list(csv.DictReader((seal.parent/'PER_FIT.csv').open(encoding='utf-8'))))==18
        completed+=['Ma-SingleRX','FAN','IB-RFF']
    rows.append(dict(dataset='Federated TIFS 2024',completed_external_methods=';'.join(completed),completed_external_configurations=len(completed),
        planned_additions='' if len(completed)==4 else 'Ma-SingleRX;FAN;IB-RFF',
        scope='S59 Shen-CE common-band/A2 adapter; FR and Long-Patch are internal controls, not external baselines',evidence=str(sources[3].relative_to(ROOT))))
    HERE.mkdir(parents=True,exist_ok=True)
    with (HERE/'EXTERNAL_COVERAGE.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(evaluation_entries=5,independent_dataset_families=4,WiSig_subsets_overlap=True,
        every_entry_already_has_four_external_methods=all(r['completed_external_configurations']>=4 for r in rows),
        sources_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},coverage=rows)
    (HERE/'EXTERNAL_COVERAGE.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# 五个评测条目的外部基线覆盖','',
        '已在五个评测条目完成HStem实验，但不是五份完全独立的数据来源：WiSig ManyRx/ManySig共享信号。不能把内部FR/Long-Patch算作外部强基线。','',
        '| 评测条目 | 已完成外部配置数 | 已有方法 | 待补 |','|---|---:|---|---|']
    for r in rows:lines.append(f"| {r['dataset']} | {r['completed_external_configurations']} | {r['completed_external_methods']} | {r['planned_additions'] or '—'} |")
    lines+=['','Shen TMC的CE/DANN来自同一论文，六配置对应五种方法家族；另有Gul联邦试验记录，未计入这里的强基线数。',
        'S53虽完成五种外部方法，但Ma/Shen/WaveMLP部分种子源训练不成功，不能宣称成功复现并全面击败SOTA。',
        'WiSig四种为已审计历史同任务参考；源划分种子、训练配方、数值环境与S55内部控制不完全相同，不作逐种子配对或纯结构贡献。',
        'Federated当前S59只有一种外部适配；S60-A新增18阶段并封存评价后才可改计四种。',
        '五条目都出现HStem/FR结果，并不意味着已经在五条目都完成统一A2和全部外部方法的同条件重训。']
    (HERE/'EXTERNAL_COVERAGE.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(entries=5,all_have_four=result['every_entry_already_has_four_external_methods'],counts={r['dataset']:r['completed_external_configurations'] for r in rows}),ensure_ascii=False))


if __name__=='__main__':main()
