"""Remaining optimizer work and conditional reuse; robust timing excludes logged idle sleep."""
from qreview_common import *
import statistics,math


def histories(path):
    return list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else []


def timing(rows):
    values=[float(r['elapsed_seconds']) for r in rows if r.get('elapsed_seconds') and 0<float(r['elapsed_seconds'])<300]
    if values:return dict(mean=statistics.mean(values),median=statistics.median(values),n=len(values),kind='measured training+validation wall; checkpoint excluded')
    dates=[]
    for r in rows:
        if r.get('finished_at'):dates.append(datetime.fromisoformat(r['finished_at']).timestamp())
    values=[b-a for a,b in zip(dates,dates[1:]) if 0<b-a<300]
    if not values:return dict(mean=None,median=None,n=0,kind='unavailable')
    return dict(mean=statistics.mean(values),median=statistics.median(values),n=len(values),kind='measured finish-to-finish wall; includes checkpoint, long gaps excluded')


def baseline_coverage():
    cohorts=list(csv.DictReader((OLD/'evidence/BASELINE_REUSE_COHORTS.csv').open(encoding='utf-8')))
    rows=[]
    for ds in ('TMC','TIFS22','ManyRx','ManySig'):
        group=[r for r in cohorts if r['dataset']==ds]
        passed=[r['method'] for r in group if r['cohort_source_eligible']=='True']
        failed=[r['method'] for r in group if r['cohort_source_eligible']!='True']
        rows.append(dict(entry=ds,qualified_existing_methods=len(passed),existing_methods='; '.join(passed),
            unqualified_historical_cohorts='; '.join(failed),planned_new_methods='Ma; Shen-CE; WaveMLP' if ds=='TIFS22' else '',
            qualification='whole fixed cohort passes source-learning gate; not a claim of optimal convergence',
            priority='repair enough methods to reach at least4, target5' if ds=='TIFS22' else 'reuse existing audited predictions'))
    per=list(csv.DictReader((ROOT/'research/s60_external/results/PER_FIT.csv').open(encoding='utf-8')))
    methods=[]
    for method in ('Ma-SingleRX','FAN','IB-RFF'):
        group=[r for r in per if r['arm']==method]
        if len(group)==6 and all(float(r['source_accuracy_pct'])>15 and r['source_collapse_flag']=='False' for r in group):methods.append(method)
    # Shen is inherited from the completed S59 source/target evaluation, separately from the18 S60-A fits.
    sealed=read(ROOT/'research/s59_cross_hardware/evidence/S59_ALL_FITS_SEAL.json')
    shen=[r for r in sealed['fits'] if r['job']['arm']=='Shen-CE-common-band']
    shen_passed=len(shen)==6 and sealed['status']=='ALL24_COMPLETE'
    for r in shen:
        history=histories(Path('D:/crossatten/.execution-s59b/runs')/r['job']['id']/'history.csv')
        shen_passed=shen_passed and float(history[r['selected_epoch']-1]['source_accuracy_pct'])>15
    if shen_passed:methods.insert(0,'Shen-CE-common-band')
    rows.insert(2,dict(entry='Federated',qualified_existing_methods=len(methods),existing_methods='; '.join(methods),
        unqualified_historical_cohorts='',planned_new_methods='WaveMLP-adapted',qualification='two directions x3 seeds; S59 Shen plus sealed S60-A source checks',
        priority='reuse4 methods; add fifth only under registered source-only qualification'))
    write_csv(PUB/'FIVE_ENTRY_BASELINE_COVERAGE.csv',rows)
    return rows


def main():
    base=Path('D:/crossatten');bc=read(ROOT/'research/s60_depth/evidence/S60BC_REGISTRATION.json');rows=[];detail=[];rates={}
    for arm in ('H2','H3','H5'):
        samples=[]
        for j in bc['jobs']:
            if j['study']=='B' and j['arm']==arm:
                samples.extend(histories(base/'.execution-s60bc/runs'/j['id']/'history.csv')[-30:])
        rates[arm]=timing(samples)
    h4=timing(histories(base/'.execution-s58/runs/A2_HStem_f0_s201/history.csv')[-50:])['median'] or statistics.median(v['median'] for v in rates.values() if v['median'])
    fed_h=timing(histories(base/'.execution-s59b/runs/N210_to_RTL__HStem-MHA__s201/history.csv')[-50:])['median']
    fed_fr=timing(histories(base/'.execution-s59b/runs/N210_to_RTL__CM-LP-FR-MHA__s201/history.csv')[-50:])['median']
    fr_a2=5*fed_fr if fed_fr else 2.2*h4
    # Single-view estimates scale arithmetic but retain validation/launch overhead. Not measured C results.
    h_a=.65*h4;fr_a=.62*fr_a2
    s60_hours=0
    for phase in ('B','C'):
        js=[j for j in bc['jobs'] if j['study']==phase];remaining_updates=0;hours=0;completed=0;epochs_remaining=0
        for j in js:
            folder=base/'.execution-s60bc/runs'/j['id'];hist=histories(folder/'history.csv');done=200 if (folder/'result.json').exists() else len(hist)
            remain=max(0,200-done);rate=rates[j['arm']]['median'] if phase=='B' else h_a if j['arm']=='H4' else fr_a if j['recipe']=='A' else fr_a2
            remaining_updates+=remain*125;hours+=remain*rate/3600;epochs_remaining+=remain;completed+=(folder/'result.json').exists()
            detail.append(dict(id=j['id'],phase=phase,arm=j['arm'],recipe=j['recipe'],epochs_done=done,epochs_remaining=remain,
                optimizer_updates_remaining=remain*125,epoch_seconds_estimate=rate,estimate_kind='measured same arm' if phase=='B' else 'scaled historical proxy; profile pending',
                continuous_hours_estimate=remain*rate/3600))
        s60_hours+=hours
        rows.append(dict(item='S60-'+phase,priority='MUST_CONTINUE_FROZEN',cells=len(js),completed_fits=completed,new_fits_min=len(js)-completed,new_fits_max=len(js)-completed,
            reused_weights_min=0,reused_weights_max=0,remaining_optimizer_updates_min=remaining_updates,remaining_optimizer_updates_max=remaining_updates,
            epoch_seconds_estimate=rates['H3']['median'] if phase=='B' else '',continuous_hours_min=.9*hours,continuous_hours_max=1.25*hours,
            timing_basis='measured per-arm B; arithmetic-scaled C proxy, not GPU kernel-hours',dependency='current S60 queue'))
    # Core freeze uses4 physical/budget arms; sensitivity candidates never enter the main phase.
    a2_lo= min(v['median'] for v in rates.values() if v['median']);a2_hi=max(v['median'] for v in rates.values() if v['median'])
    def add(item,priority,cells,newmin,newmax,reusemin,reusemax,umin,umax,tmin,tmax,dep,basis):
        rows.append(dict(item=item,priority=priority,cells=cells,completed_fits=0,new_fits_min=newmin,new_fits_max=newmax,reused_weights_min=reusemin,reused_weights_max=reusemax,
            remaining_optimizer_updates_min=umin,remaining_optimizer_updates_max=umax,epoch_seconds_estimate='',continuous_hours_min=tmin,continuous_hours_max=tmax,
            timing_basis=basis,dependency=dep))
    add('S61 physical/budget4arms','CORE',24,24,24,0,0,600000,600000,24*200*a2_lo/3600,24*200*a2_hi*1.2/3600,'S60 B/C + queue review',
        'same200ep/125updates; transfer B per-arm timing, no-channel cheaper not assumed')
    add('Selected non4-stage + A','CONDITIONAL_CORE',6,0,6,0,0,0,150000,0,6*200*h_a*1.25/3600,'only if selected depth is not4 and A-vs-A2 comparison is required','A timing proxy; no unconditional job')
    add('BN/GELU final-config check','OPTIONAL_AFTER_MAIN',12,0,12,0,12,0,300000,0,12*200*a2_hi*1.2/3600,'main tables first; use historical mechanism evidence now','not launched; only a specifically justified final-config gap can release it')
    add('MHA0/1/3 sensitivity','DEFERRED',18,0,0,0,0,0,0,0,0,'separate future scope, explicit release required','18 original configs retained; avoided450000updates')
    add('Token16/64 sensitivity','DEFERRED',12,0,0,0,0,0,0,0,0,'separate future scope, explicit release required','12 original configs retained; avoided300000updates')
    # Exact optimizer counts for4 source-only waveform runs (full registered budgets).
    wifi=read(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json');screen_updates=0;final_min=0;final_max=0;reused_screen_min=0;reused_screen_max=0
    wifi_w0=[]
    for ds in ('ManyRx','ManySig'):
        p=wifi['splits'][f'{ds}_f0_s7101'];screen_updates+=200*math.ceil(p['train_packets']/64)+40*math.ceil(p['train_packets']/128)
        reused_screen_min+=40*math.ceil(p['train_packets']/128);reused_screen_max+=200*math.ceil(p['train_packets']/64)
        for fold in range(4):
            count=wifi['splits'][f'{ds}_f{fold}_s7101']['train_packets']
            final_min+=6*40*math.ceil(count/128);final_max+=6*200*math.ceil(count/64)
            path=base/f'.execution-s55/runs/{ds}__HStem-MHA__f{fold}__s7101/history.csv'
            h=histories(path);secs=[]
            for r in h:
                for key in ('elapsed_seconds','seconds','epoch_seconds'):
                    if r.get(key):secs.append(float(r[key]));break
            if secs:wifi_w0.extend(secs)
    add('WiSig source-only A2/W0','CORE',4,4,4,0,0,screen_updates,screen_updates,None,None,'frozen LoRa core; source-only',
        'epoch time not recoverable reliably from existing W0 logs; isolated source profile required')
    # Successful old external cohorts remain reused, not silently retrained.
    add('TIFS22 repaired3methods + Fed Wave','CORE',15,0,15,0,0,0,172740,None,None,'source-only fixed grid before any new target evaluation',
        '15 planned fits; source eligibility may block whole cohorts; native early stopping conditional; isolated profile pending')
    add('External source diagnostics','DIAGNOSTIC_SEPARATE',22,0,22,0,0,0,49840,None,None,'bounded source grid; not counted as formal fits','40ep candidate checks; must log discarded weights and updates')
    add('Final core/FR5entries','CORE_REUSE_FIRST',78,46,70,8,32,final_min-reused_screen_min,
        final_max-reused_screen_max+278400,None,None,'single final config; exact checkpoint equivalence check',
        '78 evaluation cells, not78 new fits; exact counts use46WiSig fits plus0/9/18/24LoRa fits; chosen mode/depth unknown; profile pending')
    add('Qualified historical WiSig baselines','REUSE',96,0,0,96,96,0,0,0,0,'24 source index hashes already matched','four native methods,4folds,3seeds,2subsets; preserve environment provenance')
    add('Protected confirmation','FINAL_EVALUATION_ONLY',0,0,0,12,12,0,0,0,0,'final config and five-entry tables complete and frozen','12 frozen TMC core/FR checkpoints,6RX; no training')
    scenarios=[]
    for name,lora_new,reuse,lora_updates in [('4stage_A2',0,32,0),('non4stage_A2',9,23,64200),('A_recipe',18,14,128400),('changed_physical_recipe',24,8,278400)]:
        scenarios.append(dict(scenario=name,total_evaluation_cells=78,new_final_fits=46+lora_new,reused_checkpoint_cells=reuse,
            new_updates_if_WiSig_W0=final_min-reused_screen_min+lora_updates,new_updates_if_WiSig_A2=final_max-reused_screen_max+lora_updates))
    write_csv(PUB/'FINAL_REUSE_SCENARIOS.csv',scenarios)
    profile_path=PUB/'ISOLATED_COMPONENT_PROFILE.csv'
    if profile_path.exists():
        profiles=list(csv.DictReader(profile_path.open(encoding='utf-8')))
        lookup={(r['dataset'],r['arm'],r['recipe']):r for r in profiles}
        def estimate(dataset,arm,mode,count,val):
            r=lookup[dataset,arm,mode];batch=int(r['unique_batch']);steps=math.ceil(count/batch)
            return steps*float(r['step_wall_mean_seconds'])+float(r['source_validation_wall_seconds'])*val/int(r['source_validation_packets'])+float(r['fit_only_BN_calibration_wall_seconds'])*count/int(r['source_train_packets'])+float(r['CPU_model_snapshot_wall_seconds'])+float(r['checkpoint_serialization_wall_seconds'])
        for r in rows:
            if r['item']=='WiSig source-only A2/W0':
                hours=sum((200*estimate(ds,'H','A2',wifi['splits'][f'{ds}_f0_s7101']['train_packets'],wifi['splits'][f'{ds}_f0_s7101']['validation_packets'])+40*estimate(ds,'H','W0',wifi['splits'][f'{ds}_f0_s7101']['train_packets'],wifi['splits'][f'{ds}_f0_s7101']['validation_packets']))/3600 for ds in ('ManyRx','ManySig'))
                r.update(continuous_hours_min=.85*hours,continuous_hours_max=1.2*hours,timing_basis='isolated current source profile; full-screen budgets')
            elif r['item'] in ('TIFS22 repaired3methods + Fed Wave','External source diagnostics'):
                native=[('TIFS22','Ma-Spec-Siamese',160,3),('TIFS22','Shen-CIS-CE',500,3),('TIFS22','WaveMLP-adapted',200,3),('Fed_N210_to_RTL','WaveMLP-adapted',200,6)]
                hours=sum(float(lookup[ds,arm,'native']['projected_epoch_wall_seconds'])*(240 if ds=='TIFS22' else 160) /3600 if r['priority']=='DIAGNOSTIC_SEPARATE' else float(lookup[ds,arm,'native']['projected_epoch_wall_seconds'])*epochs*count/3600 for ds,arm,epochs,count in native)
                r.update(continuous_hours_min=0.,continuous_hours_max=1.2*hours,timing_basis='isolated native source profile; max budgets, source eligibility and early stopping remain unknown')
            elif r['item']=='Final core/FR5entries':
                totals=[]
                for mode,epochs in [('A2',200),('W0',40)]:
                    hours=0
                    for ds in ('ManyRx','ManySig'):
                        for fold in range(4):
                            part=wifi['splits'][f'{ds}_f{fold}_s7101']
                            for arm in ('H','FR'):
                                repeats=2 if fold==0 and arm=='H' else 3
                                hours+=repeats*epochs*estimate(ds,arm,mode,part['train_packets'],part['validation_packets'])/3600
                    totals.append(hours)
                extra=(6*200*fr_a2+3*200*(.45*h4+.45*fr_a2)+6*200*(.2*h4+.2*fr_a2))/3600
                r.update(continuous_hours_min=.85*min(totals),continuous_hours_max=1.25*(max(totals)+extra),timing_basis='isolated waveform profiles scaled by actual fold train/val counts; exact reuse scenarios still conditional')
    coverage=baseline_coverage()
    write_csv(PUB/'REMAINING_EXECUTION_MATRIX.csv',rows);write_csv(PUB/'S60_REMAINING_FIT_DETAIL.csv',detail)
    write(PUB/'BUDGET_SNAPSHOT.json',dict(time=now(),S60_continuous_training_validation_hours_estimate=s60_hours,S60_timing=rates,
        canonical_H4_A2_epoch_seconds=h4,FR_A2_epoch_seconds_proxy=fr_a2,
        removed_from_pre_freeze_main_fits=42,removed_from_pre_freeze_main_updates=1050000,
        avoided_main_loop_hours_range=[42*200*a2_lo/3600,42*200*a2_hi*1.2/3600],
        GPU_kernel_hours_measured=False,unmeasured_hours_are_null=True,
        total_S61_deadline='not claimed until chosen depth/recipe, reuse qualification and isolated source profiles are available',
        measurement_limit='Historical logs aggregate train+validation; augment/forward/backward/save cannot be reconstructed separately.'))
    proposal=dict(status='READY_FOR_QUEUE_REVIEW',time_basis_snapshot_sha256=digest(PUB/'BUDGET_SNAPSHOT.json'),
        previous_S61_registration_sha256=digest(OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json'),
        core_variants=['no_CFO','no_phase','no_channel','two_view_AWGN'],core_ablation_fits=24,core_ablation_updates=600000,
        deferred_sensitivity=['MHA0','MHA1','MHA3','token16','token64'],deferred_sensitivity_fits=30,
        historical_BN_GELU_first=True,BN_GELU_auto_launch=False,final_components_auto_launch=False,
        non4_A_conditional_max_fits=6,final_core_cells=78,final_core_new_fits_range=[46,70],final_core_reused_range=[8,32],
        native_external_reuse=True,no_precision_batch_epoch_or_seed_change_to_S60=True,
        prerequisites=['all S60 B/C fits sealed','isolated source performance profile','materialized reuse/budget matrix','explicit decision tied to this plan hash'],
        review_gate='REVIEW_REQUIRED before any S61 formal fit',code_sha256={str(p):digest(p) for p in sorted(HERE.glob('*.py'))})
    if not PLAN.exists() or not DECISION.exists() or read(DECISION).get('status')!='APPROVED':write(PLAN,proposal)
    if not DECISION.exists() or read(DECISION).get('status')=='REVIEW_REQUIRED':
        write(DECISION,dict(status='REVIEW_REQUIRED',plan_sha256=digest(PLAN),reason='User requests queue review before S61 formal training; current matrix and performance report are review material.'))
    lines=['# 精简队列与计算预算','',f'快照：{now()}。S60剩余连续训练/验证墙钟估计{s60_hours:.1f}小时，不含系统睡眠。','',
        '| 项目 | 优先级 | 新拟合数 | 可复用权重/结果 | 剩余更新 | 连续小时估计 |','|---|---|---:|---:|---:|---|']
    for r in rows:
        est='待隔离profile' if r['continuous_hours_max'] is None else f"{r['continuous_hours_min']:.1f}–{r['continuous_hours_max']:.1f}"
        lines.append(f"| {r['item']} | {r['priority']} | {r['new_fits_min']}–{r['new_fits_max']} | {r['reused_weights_min']}–{r['reused_weights_max']} | {r['remaining_optimizer_updates_min']}–{r['remaining_optimizer_updates_max']} | {est} |")
    lines+=['','主冻结前标准消融从66降为24，减少42次/105万次更新。其中MHA/Token30次明确暂缓；BN/GELU先用历史机制证据，新增精确对照另审。',
        '未有可比较日志的方法以空值/待profile显示；0小时仅表示明确暂缓/复用，或早停条件下尚无可保证的下界。禁止把未知时间加总成准确截止日。',
        '78格最终评价只可能新增46–70次训练，随最终深度和配方决定；不把78全部按新训计费。',
        '表内训练/验证墙钟是连续计算代理，不是CUDA事件测得的纯GPU核小时。源诊断与正式训练分开计数。',
        'S60结束后只生成隔离profile及实际分支预算，审核通过前不自动启动S61。旧登记及结果未覆盖。']
    lines+=['','## 五条目外部基线覆盖','',
        '| 评测条目 | 已通过整组源学习检查的方法数 | 可复用方法 | 需要补齐 |',
        '|---|---:|---|---|']
    for r in coverage:lines.append(f"| {r['entry']} | {r['qualified_existing_methods']} | {r['existing_methods']} | {r['planned_new_methods'] or '复用'} |")
    lines+=['','当前TIFS22还未达到至少4种强基线的门槛，不能宣称五条目主表已完成。FR为内部对照，不计入外部方法数。',
        '这是五个评测条目、四个数据家族；ManyRx与ManySig来自WiSig且存在重叠，不表述为五个完全独立的数据集。']
    (HERE/'SLIM_EXECUTION_MATRIX.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(S60_remaining_hours_estimate=s60_hours,core_ablations=24,deferred_sensitivity=30,review='REVIEW_REQUIRED')))


if __name__=='__main__':main()
