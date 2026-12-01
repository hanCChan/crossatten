"""Build and publish the completed six-fit and three-model evidence."""
import base64
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import time
import zipfile

from common import HERE, HISTORICAL, JOBS, ROOT, csv_write, read, sha, write

REVIEWED_COMMIT = 'cf8cdae1c4a0919706d47f527e0d397756176ddd'
OUT = Path('D:/crossatten/outputs')
TRAIN_LOG = HERE/'scratch'/'s46c_formal'
PROTECTED = ('publication/tifs_hstem','26-long-patch-control','07-wifi-osu',
             'research/s45b_physics_protocol','research/s46b_compute_matched_fr',
             'research/s48_feature_stability','research/s47_independent_lora')
NAMES = {'H0':'HStem','LP':'Long-Patch','FR':'CM-LP-FR'}


def rows(name):
    with (HERE/name).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def stage_primary():
    features = rows('S48B_FEATURES.csv')
    decisions = rows('S48B_DECISIONS.csv')
    flips = rows('S48B_PAIR_FLIPS.csv')
    geometry = rows('S48B_DECOMPOSITION.csv')
    groups = []
    for family, reference in [('CFO','clean'), ('Timing','common_content')]:
        selected = [r for r in geometry if (r['family'],r['reference'],r['layer'])==(family,reference,'pooled64')]
        levels = sorted({r['strength'] for r in selected},key=float)
        for strength in levels:
            for a,b in [('H0','LP'),('H0','FR'),('FR','LP')]:
                pair = f'{a}/{b}'
                key = (family,strength,reference)
                gs = [r for r in selected if r['strength']==strength and r['pair']==pair]
                arms = {arm:[r for r in decisions if (r['family'],r['strength'],r['reference'])==key and r['arm']==arm]
                        for arm in (a,b)}
                ps = {arm:[r for r in flips if (r['family'],r['strength'],r['reference'])==key and r['pair']==pair and r['arm']==arm]
                      for arm in (a,b)}
                fs = {arm:[r for r in features if (r['family'],r['strength'],r['reference'])==key
                      and r['arm']==arm and r['layer']=='pooled64'] for arm in (a,b)}
                if any(len(bucket)!=6 for bucket in [gs,*arms.values(),*ps.values(),*fs.values()]):
                    raise ValueError(f'Incomplete level: {key}/{pair}')
                out = dict(family=family, strength=strength, reference=reference, pair=pair, fits=6)
                for field in ('log_ratio_advantage','log_drift_contribution','log_separation_contribution'):
                    out[field] = mean(float(v[field]) for v in gs) if all(v[field]!='' for v in gs) else None
                for prefix,arm in [('first',a),('second',b)]:
                    for field in ('clean_accuracy','perturbed_accuracy','drop_pp','normalized_margin_loss'):
                        out[prefix+'_'+field] = mean(float(v[field]) for v in arms[arm])
                    out[prefix+'_pair_flip_rate'] = mean(float(v['common_correct_flip_fraction']) for v in ps[arm]) if all(
                        v['common_correct_flip_fraction']!='' for v in ps[arm]) else None
                    for field in ('B_clean','W_clean','effective_rank_perturbed'):
                        out[prefix+'_'+field] = mean(float(v[field]) for v in fs[arm])
                groups.append(out)
    csv_write(HERE/'S48B_PRIMARY_SUMMARY.csv',groups)
    return groups


def round_report():
    s46 = read(HERE/'S46C_RESULTS.json')
    s48 = read(HERE/'S48B_EXECUTION.json')
    if s46['status']!='COMPLETE' or s46['optimizer_steps']!=150000 or s48['status']!='COMPLETE':
        raise ValueError('Both research stages must be complete')
    if s46['source_seal_sha256'] != sha(HERE/'S46C_SEAL.json'):
        raise ValueError('S46-C seal mismatch')
    stream_audit = []
    for fold,seed in JOBS:
        name = f'f{fold}_s{seed}'
        run = HERE/'runs'/name
        historic = HISTORICAL/'evidence'/('LP_'+name)
        recorded = read(run/'metrics.json')
        run_config = read(run/'run_config.json')
        stream = recorded['stream_trace'][0]
        expected = read(historic/'streams.json')
        pairing = read(historic/'pairing.json')
        stream_audit.append(dict(fit=name,updates=recorded['steps'],selected_epoch=recorded['selected_epoch'],
            data_seed_equal=run_config['data_seed']==expected['data_seed'],
            shared_initialization_equal=run_config['initial_shared_sha256']==pairing['initial_shared_sha256'],
            first_permutation_equal=stream['permutation_sha256']==expected['permutation_sha256'],
            first_augmented_iq_equal=stream['noise_batch_sha256']==expected['first_augmented_batch_sha256']))
    fields = ('data_seed_equal','shared_initialization_equal','first_permutation_equal','first_augmented_iq_equal')
    streams_match = all(row[key] and row['updates']==25000 for row in stream_audit for key in fields)
    write(HERE/'S46C_EXECUTION_AUDIT.json',dict(first_batch_and_shared_initialization_match=streams_match,fits=stream_audit,
        scope='Exact first permutation and AWGN batch digests against the registered LP fits, plus shared initialization.'))
    groups = stage_primary()
    primary = next(row for row in s46['comparisons'] if (row['a'],row['b'])==('H0','FR'))
    report = ['# S46-C 与 S48-B 完整结果','',
        'S46-C 在锁定的 Shen P-H5×160 上完成六次 CM-LP-FR 拟合，共 150,000 次优化更新。六组模型和源验证历史封存后进行统一 held-out RX 评估。S48-B 按 S48-A 冻结的 500 个唯一源验证包、扰动网格、表示接口和指标分析已封存 FR 权重。','',
        '## 计算预算与跨接收机识别','',
        '| 模型 | 准确率 | macro-F1 | 最差 RX | 最差 RX 准确率 |','|---|---:|---:|---|---:|']
    for r in s46['summaries']:
        report.append(f"| {NAMES[r['arm']]} | {r['accuracy_pct']:.3f}% | {r['macro_f1_pct']:.3f}% | {r['worst_rx']} | {r['worst_rx_accuracy_pct']:.3f}% |")
    report.extend(['','| 配对 | 平均差 (pp) | 条件 RX 95% 区间 (pp) | 两折均值 (pp) | 正差模型对 |',
                   '|---|---:|---:|---:|---:|'])
    for r in s46['comparisons']:
        lo,hi = r['conditional_rx_ci95_pp']
        f0,f1 = r['fold_deltas_pp']
        report.append(f"| {NAMES[r['a']]} − {NAMES[r['b']]} | {r['mean_delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {f0:+.3f}, {f1:+.3f} | {r['positive_pairs']}/6 |")
    criteria = [(primary['mean_delta_pp']>=.5,'均值至少 +0.5 pp'),
                (min(primary['fold_deltas_pp'])>0,'两折均为正'),
                (primary['positive_pairs']>=5,'六组中至少五组为正'),
                (primary['conditional_rx_ci95_pp'][0]>0,'条件区间下界大于零')]
    report.extend(['', '预注册联合判据' + ('全部通过。' if primary['primary_decision_met'] else '未全部通过。')])
    report.append('。'.join(f'{label}{("通过" if passed else "未通过")}' for passed,label in criteria)+'。')
    report.append('区间对十台固定评估 RX 在三种子上的平均差进行成组重采样。FR 与 HStem 具有相同 tokenizer Conv MAC，所用分组、分支求和和实际梯度覆盖仍有差异。FR 与 LP 的差值反映整套高分辨率通道处理及长卷积实现的差异。')
    report.append('S46C_EXECUTION_AUDIT.json 记录与历史 LP 的配对流检查。'
                  + ('六组共享初始化、首轮包顺序和首个 AWGN 批次的摘要均相同。' if streams_match
                     else '部分配对流检查存在差异，应结合逐项记录解释对应模型对。'))
    report.extend(['','## 同口径实测成本','',
        '| 模型 | Batch | p50 ms | p95 ms | 包/秒 | Peak allocated MiB | Tokenizer Conv MAC |','|---|---:|---:|---:|---:|---:|---:|'])
    for m in s46['costs']['measurements']:
        arm=m['arm']
        report.append(f"| {NAMES[arm]} | {m['batch']} | {m['median_ms']:.3f} | {m['p95_ms']:.3f} | {m['packets_per_second']:.1f} | {m['peak_allocated_bytes']/2**20:.2f} | {s46['tokenizer_conv_macs'][arm]:,} |")
    report.extend(['',s46['costs']['scope'],'','## 三模型表示与分类决策','',
        '汇总先对每档的六组模型对求均值，再对注册的非零档位等权平均。时移行以共同内容对照为基准，CFO 行以原干净包为基准。翻转率的共同正确集合按模型对取交集，每行两数使用同一集合。','',
        '| 扰动 | 对比 | 扰动后准确率 | 共同正确翻转率 | 归一化 margin 损失 | log 漂移项 | log 类间距项 |',
        '|---|---|---:|---:|---:|---:|---:|'])
    for family in ('CFO','Timing'):
        for a,b in [('H0','LP'),('H0','FR'),('FR','LP')]:
            selected = [r for r in groups if r['family']==family and r['pair']==f'{a}/{b}' and float(r['strength'])!=0]
            def av(key,scale=1):
                values = [v[key] for v in selected]
                return scale*mean(values) if all(v is not None for v in values) else None
            def fmt(value,precision=2):
                return f'{value:.{precision}f}' if value is not None else '未定义'
            acc = ' / '.join(fmt(av(n+'_perturbed_accuracy',100))+'%' for n in ('first','second'))
            flip = ' / '.join(fmt(av(n+'_pair_flip_rate',100))+'%' for n in ('first','second'))
            margins = ' / '.join(fmt(av(n+'_normalized_margin_loss'),3) for n in ('first','second'))
            report.append(f"| {family} | {NAMES[a]} / {NAMES[b]} | {acc} | {flip} | {margins} | "
                          f"{fmt(av('log_drift_contribution'),4)} | {fmt(av('log_separation_contribution'),4)} |")
    report.extend(['','优势为正的漂移项对应第一模型漂移更小，优势为正的类间距项对应第一模型 B 更大。两者加总为 log 比值差，是度量分解。其证据范围是已登记的源验证样本、档位与硬件。不同剂量、方向与种子的完整值保留在 CSV 中。','',
        'S47 仍处于暂停状态。本轮论文和历史评估保持在审核版本。'])
    (HERE/'S46C_S48B_REPORT.zh-CN.md').write_text('\n'.join(report)+'\n',encoding='utf-8',newline='\n')


def collect():
    bundle = {}
    for name in ('S46C_PROTOCOL.json','S46C_AUTHORIZATION.json','S46C_SMOKE.json','S46C_SMOKE_LOG.json',
                 'S46C_SMOKE_ATTEMPT_1.json','S46C_SEAL.json','S46C_PER_FIT.csv','S46C_RESULTS.json','S46C_EXECUTION_AUDIT.json',
                 'S48A_FROZEN.json','S48A_EXECUTION.json','S48B_BINDING.json','S48B_EXECUTION.json',
                 'S48B_FEATURES.csv','S48B_DECISIONS.csv','S48B_PAIR_FLIPS.csv','S48B_DECOMPOSITION.csv',
                 'S48B_PRIMARY_SUMMARY.csv','S46C_S48B_REPORT.zh-CN.md',
                 's46c.py','s46c_report.py','common.py','s48a.py','s48b.py','report_completed_round.py','complete_after_training.py'):
        bundle[name]=HERE/name
    for fold,seed in JOBS:
        fit = f'f{fold}_s{seed}'
        folder = HERE/'runs'/fit
        for name in ('history.csv','run_config.json','metrics.json','model.pt','recovery.jsonl','failures.txt'):
            if (folder/name).is_file():
                bundle[f'runs/{fit}/{name}'] = folder/name
        for stage in ('s48a','s48b'):
            name=f'{fit}_packets.csv'
            bundle[f'packet_margins/{stage}/{name}'] = HERE/'scratch'/stage/name
    for folder in (TRAIN_LOG,HERE/'scratch'/'s46c_completion'):
        for p in folder.glob('*.txt'):
            bundle[f'logs/{folder.name}/{p.name}'] = p
    return bundle


def package(head):
    files = collect()
    seal = read(HERE/'S46C_SEAL.json')
    for fit,manifest in seal['models'].items():
        for name,digest in manifest.items():
            if sha(files[f'runs/{fit}/{name}'])!=digest:
                raise ValueError(f'Verification failed for {fit}/{name}')
    records = {}
    for name,path in files.items():
        records[name]=dict(sha256=sha(path),bytes=path.stat().st_size)
    manifest = dict(status='COMPLETE',reviewed_commit=REVIEWED_COMMIT,results_commit=head,files=records)
    OUT.mkdir(exist_ok=True)
    final = OUT/'HStem_TIFS_S46C_S48B_Results.zip'
    temp = final.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as target:
        for name,path in sorted(files.items()):
            target.write(path,name)
        target.writestr('DELIVERY_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(temp) as target:
        if target.testzip() is not None:
            raise IOError('Result package CRC check failed')
    temp.replace(final)
    final.with_suffix('.zip.sha256').write_text(f'{sha(final)}  {final.name}\n',encoding='ascii')
    print(f'Complete results bundle: {final}',flush=True)
    return final


def commit_results():
    subprocess.run(['git','diff','--exit-code',REVIEWED_COMMIT,'--',*PROTECTED],cwd=ROOT,check=True)
    relative = HERE.relative_to(ROOT).as_posix()
    names = [p for pattern in ('S46C_*.json','S46C_*.csv','S48B_*.json','S48B_*.csv')
             for p in HERE.glob(pattern)]
    names += [HERE/'S46C_S48B_REPORT.zh-CN.md']
    for fold,seed in JOBS:
        run = HERE/'runs'/f'f{fold}_s{seed}'
        evidence = HERE/'s46c_fit_evidence'/run.name
        evidence.mkdir(parents=True,exist_ok=True)
        for name in ('history.csv','metrics.json','run_config.json','recovery.jsonl','failures.txt'):
            if (run/name).exists():
                target = evidence/name
                target.write_bytes((run/name).read_bytes())
                names.append(target)
    staged = subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not n.startswith(relative+'/') for n in staged):
        raise RuntimeError('Repository contains unrelated staged changes')
    subprocess.run(['git','add','--',*[str(p.relative_to(ROOT)) for p in names]],cwd=ROOT,check=True)
    staged = subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if staged:
        subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@openai.com','commit','-m',
                        'Report sealed S46-C fits and matched S48-B diagnostics'],cwd=ROOT,check=True)
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def push_result(head):
    branch = 'writing/tifs-hstem-submission'
    remote_url = subprocess.check_output(['git','remote','get-url','origin'],cwd=ROOT,text=True).strip()
    if remote_url != 'https://github.com/hanCChan/crossatten.git':
        raise ValueError('Unexpected GitHub destination')
    token = Path('D:/crossatten/stage_1/refs/token.txt').read_text(encoding='utf-8-sig').strip()
    secret = base64.b64encode(('x-access-token:'+token).encode()).decode()
    environment = {key:value for key,value in os.environ.items()
                   if not key.startswith('GIT_TRACE') and key!='GIT_CURL_VERBOSE'}
    environment.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='http.https://github.com/.extraheader',
                       GIT_CONFIG_VALUE_0='AUTHORIZATION: basic '+secret,GIT_TERMINAL_PROMPT='0')
    args = ['git','-c','credential.helper=','-c','core.askPass=','-c','http.followRedirects=false']
    def run(*command):
        result = subprocess.run(args+list(command),cwd=ROOT,env=environment,stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,timeout=45)
        output = result.stdout.decode('utf-8',errors='replace').replace(token,'[REDACTED]').replace(secret,'[REDACTED]')
        if result.returncode:
            raise RuntimeError(output)
        return output
    remote = f'refs/heads/{branch}'
    print(run('push','origin',head+':'+remote).strip(),flush=True)
    if run('ls-remote','origin',remote).split()[0] != head:
        raise RuntimeError('Remote commit mismatch')


def main():
    round_report()
    head = commit_results()
    result = package(head)
    for attempt in range(1, 4):
        try:
            push_result(head)
            break
        except (RuntimeError, subprocess.TimeoutExpired):
            if attempt == 3:
                raise
            print(f'GitHub publish/verification failed on attempt {attempt}; retrying the same commit.',flush=True)
            time.sleep(15 * attempt)
    write(HERE/'scratch'/'s46c_completion'/'delivery.json',dict(status='COMPLETE_REMOTE_VERIFIED',
        commit=head,package=str(result),package_sha256=sha(result)))


if __name__=='__main__':
    main()
