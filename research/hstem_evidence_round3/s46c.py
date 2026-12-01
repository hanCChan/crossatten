"""Registered, resumable S46-C runner. The smoke uses the same fit loop."""
import argparse
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import numpy as np
from common import BASE, CACHE, HERE, HISTORICAL, JOBS, PROTOCOL, ROOT, S26, array_sha, csv_write, read, reference, sha, source_ids, source_path, write
from cm_lp_fr import archived_build, build_fr, shared_hash, stable_seed
import torch
import torch.nn.functional as F
from xa.frontends import awgn
from s26_training import learning_rate, setup

REG = HERE / 'S46C_PROTOCOL.json'
AUTH = HERE / 'S46C_AUTHORIZATION.json'
RUNS = HERE / 'runs'
SMOKE = HERE / 'scratch' / 's46c_smoke_v2'


def atomic_save(path, state):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    os.replace(temp, path)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def prepare():
    draft_path = ROOT / 'research/s46b_compute_matched_fr/registration.s46c.draft.json'
    draft = read(draft_path)
    code = [Path(__file__), HERE / 'common.py', HERE / 's46c_report.py', ROOT / draft['model_code'],
            HISTORICAL / 's26_training.py', HISTORICAL / 'registration.json',
            HISTORICAL / 'EVALUATION.json', ROOT / 'configs/protocol.json']
    if sha(ROOT / draft['model_code']) != draft['model_code_sha256']:
        raise ValueError('CM-LP-FR differs from the reviewed candidate')
    recipe = dict(epochs=200, batch=64, steps_per_epoch=125, train_packets=8000, validation_packets=2000,
        optimizer='AdamW', learning_rate=.001, weight_decay=.0005, warmup_epochs=5,
        remaining_schedule='S26 cosine by zero-based global update', awgn_snr_db=[0,50],
        evaluation_batch=128, precision='CUDA FP32, matmul TF32 off, cuDNN TF32 on',
        selection='Earliest minimum clean source RX-equal cross entropy',
        fit_count=6, update_budget=150000, snapshot_interval_updates=25)
    write(REG, dict(date='2026-12-01', status='READY_FOR_AUTHOR_AUTHORIZATION', baseline_commit=BASE,
        candidate=draft['candidate'], jobs=[list(job) for job in JOBS], recipe=recipe,
        bootstrap=dict(seed=26026, replicates=10000, unit='10 fixed receiver means across seeds'),
        criteria=draft['proposed_thresholds'], registration_draft_sha256=sha(draft_path),
        code_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in code},
        historical_reference_digests={f'{arm}/f{f}/s{s}': reference(arm,f,s)[1] for f,s in JOBS for arm in ('H0','LP')},
        report_only_access='All six selected checkpoints, source histories and run records sealed and SHA-verified first'))
    print('Reviewable S46-C protocol written. Formal runner requires explicit author authorization bound to its SHA-256.', flush=True)


def authorized():
    reg = read(REG)
    if not AUTH.exists():
        raise PermissionError('The supplied instruction requires explicit author authorization before S46-C starts')
    approval = read(AUTH)
    if approval.get('author_confirmed') is not True or approval.get('protocol_sha256') != sha(REG):
        raise PermissionError('Author authorization does not match this protocol')
    for name, digest in reg['code_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Protocol source mismatch: {name}')
    return reg


def selected_cache(folder, rx):
    if folder.resolve() != CACHE / rx:
        raise PermissionError('Cache redirection')
    dataset = {key: np.load(folder / (key + '.npy'), mmap_mode='r', allow_pickle=False) for key in ('x','y','rows')}
    expected = S26['source_caches'][rx]
    for key, suffix in [('x','iq_float32'),('y','labels'),('rows','rows')]:
        if array_sha(dataset[key]) != expected[f'selected_{suffix}_sha256']:
            raise ValueError(f'Frozen cache digest mismatch: {rx}/{key}')
    return dataset


def source_data(fold):
    parts = [[], []]
    for number, rx in enumerate(PROTOCOL['folds'][fold]['source']):
        folder = source_path(fold, rx, 'source_train')
        y, _, train, validation = source_ids(fold, rx)
        data = selected_cache(folder, rx)
        for part, indices in zip(parts, (train, validation)):
            part.append(dict(x=data['x'][indices], y=y[indices], rx=np.full(len(indices), number)))
    return tuple({key:np.concatenate([v[key] for v in part]) for key in ('x','y','rx')} for part in parts)


@torch.inference_mode()
def predict(model, inputs, batch):
    model.eval()
    return torch.cat([model(inputs[k:k+batch]) for k in range(0,len(inputs),batch)])


def rng_state(order, noise):
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
        python=random.getstate(), numpy=np.random.get_state(), order=order.get_state(), noise=noise.get_state())


def restore_rng(state, order, noise):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    order.set_state(state['order'])
    noise.set_state(state['noise'])


def fit(out, fold, seed, tr, va, recipe, provenance, pause_step=None):
    out.mkdir(parents=True, exist_ok=True)
    latest = out / 'resume.pt'
    data_seed = stable_seed('P-H5x160', fold, seed)
    setup(data_seed)
    model = build_fr(data_seed)
    shared = shared_hash(model)
    if shared != shared_hash(archived_build('H0', data_seed)):
        raise ValueError('Shared initialization differs from HStem')
    model = model.cuda()
    train, val = [{k:torch.as_tensor(v, device='cuda') for k,v in part.items()} for part in (tr,va)]
    for data in (train, val):
        data['y'] = data['y'].long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['learning_rate'], weight_decay=recipe['weight_decay'])
    order = torch.Generator(device='cuda').manual_seed(data_seed)
    noise = torch.Generator(device='cuda').manual_seed(data_seed+1)
    epochs, steps, batch = (recipe[k] for k in ('epochs','steps_per_epoch','batch'))
    if len(train['y']) != steps*batch or len(val['y']) != recipe['validation_packets']:
        raise ValueError('Recipe/source content count mismatch')
    state = dict(epoch=1, cursor=0, step=0, permutation=None, history=[], best=None, selected_epoch=None,
                 selected_model=None, loss_sum=0., hit_count=0, elapsed=0., stream_trace=[])
    if latest.exists():
        snapshot = torch.load(latest, map_location='cpu', weights_only=False)
        if snapshot['provenance'] != provenance:
            raise ValueError('Resume provenance mismatch')
        model.load_state_dict(snapshot['model'], strict=True)
        optimizer.load_state_dict(snapshot['optimizer'])
        restore_rng(snapshot['rng'], order, noise)
        state = snapshot['state']
        with (out / 'recovery.jsonl').open('a',encoding='utf-8') as stream:
            import json
            stream.write(json.dumps({key:state[key] for key in ('epoch','cursor','step')}) + '\n')
    else:
        write(out / 'run_config.json', dict(fold=fold, seed_label=seed, data_seed=data_seed, recipe=recipe,
            initial_shared_sha256=shared, provenance=provenance, gpu=torch.cuda.get_device_name(), torch=torch.__version__))
    start = time.perf_counter()
    earlier = state['elapsed']

    def save():
        state['elapsed'] = earlier + time.perf_counter() - start
        atomic_save(latest, dict(provenance=provenance, state=state, model=cpu_state(model),
            optimizer=optimizer.state_dict(), rng=rng_state(order,noise)))

    try:
        while state['epoch'] <= epochs:
            model.train()
            if state['permutation'] is None:
                state['permutation'] = torch.randperm(len(train['y']), device='cuda', generator=order).cpu()
            while state['cursor'] < steps:
                begin = state['cursor'] * batch
                ids = state['permutation'][begin:begin+batch].cuda()
                lr = learning_rate(state['step'],steps,epochs)
                optimizer.param_groups[0]['lr'] = lr
                x,y = train['x'][ids],train['y'][ids]
                x = awgn(x,*recipe['awgn_snr_db'],noise)
                if state['step'] == 0 or recipe.get('smoke'):
                    state['stream_trace'].append(dict(step=state['step'], lr=lr,
                        permutation_sha256=array_sha(state['permutation'].numpy()),
                        noise_batch_sha256=array_sha(x.detach().cpu().numpy())))
                logits = model(x)
                loss = F.cross_entropy(logits,y)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                state['loss_sum'] += float(loss.detach())*batch
                state['hit_count'] += int((logits.argmax(1)==y).sum())
                state['cursor'] += 1
                state['step'] += 1
                if state['step'] == pause_step:
                    save()
                    return 'PAUSED_SMOKE'
                if state['cursor'] < steps and state['step'] % recipe['snapshot_interval_updates'] == 0:
                    save()
            logits = predict(model,val['x'],recipe['evaluation_batch'])
            ce = float(torch.stack([F.cross_entropy(logits[val['rx']==r],val['y'][val['rx']==r])
                                    for r in torch.unique(val['rx'])]).mean())
            if not math.isfinite(ce):
                raise ValueError('Nonfinite validation loss')
            if state['best'] is None or ce < state['best']:
                state['best'], state['selected_epoch'] = ce,state['epoch']
                state['selected_model'] = cpu_state(model)
            row = dict(epoch=state['epoch'], update=state['step'], train_ce=state['loss_sum']/len(train['y']),
                train_accuracy=state['hit_count']/len(train['y']), source_val_ce=ce,
                source_val_accuracy=float((logits.argmax(1)==val['y']).float().mean()), lr=optimizer.param_groups[0]['lr'])
            state['history'].append(row)
            state.update(epoch=state['epoch']+1,cursor=0,permutation=None,loss_sum=0.,hit_count=0)
            save()
            csv_write(out / 'history.csv',state['history'])
            if row['epoch'] % 5 == 0 or row['epoch'] == 1:
                print(f'S46-C f{fold}/s{seed} epoch {row["epoch"]}/{epochs} source CE {ce:.5f}',flush=True)
        if state['step'] != epochs*steps:
            raise ValueError('Update budget mismatch')
        # Regenerate both derivatives from the authoritative atomic resume state.
        csv_write(out / 'history.csv',state['history'])
        atomic_save(out / 'model.pt',state['selected_model'])
        write(out / 'metrics.json', dict(status='COMPLETE',fold=fold,seed=seed,steps=state['step'],
            params=sum(p.numel() for p in model.parameters()),selected_epoch=state['selected_epoch'],source_val_ce=state['best'],
            model_sha256=sha(out/'model.pt'),history_sha256=sha(out/'history.csv'),elapsed_seconds=state['elapsed'],
            stream_trace=state['stream_trace'],provenance=provenance))
        return 'COMPLETE'
    except Exception:
        with (out/'failures.txt').open('a',encoding='utf-8') as stream:
            stream.write(traceback.format_exc()+'\n')
        raise


def smoke_arrays():
    rng = np.random.default_rng(460320)
    tr = dict(x=rng.normal(size=(8,2,8192)).astype('float32'), y=np.arange(8,dtype=np.int64), rx=np.tile([0,1],4))
    va = dict(x=rng.normal(size=(4,2,8192)).astype('float32'), y=np.arange(4,dtype=np.int64), rx=np.tile([0,1],2))
    return tr,va


def smoke_worker(label):
    tr,va = smoke_arrays()
    recipe = dict(read(REG)['recipe'], epochs=7, batch=2, steps_per_epoch=4,train_packets=8,
        validation_packets=4, evaluation_batch=2, snapshot_interval_updates=2,smoke=True)
    location = SMOKE / ('full' if label == 'full' else 'interrupted')
    return fit(location,0,201,tr,va,recipe,{'synthetic':True,'protocol_sha256':sha(REG)},
               pause_step=23 if label == 'interrupt' else None)


def smoke():
    if SMOKE.exists():
        raise FileExistsError('Smoke artifacts already exist. Retain them before choosing a new run directory.')
    SMOKE.mkdir(parents=True)
    log = []
    for label in ('full','interrupt','resume'):
        result = subprocess.run([sys.executable,str(Path(__file__).resolve()),'smoke-worker',label],capture_output=True,text=True)
        log.append(dict(phase=label,exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr))
        write(HERE/'S46C_SMOKE_LOG.json',log)
        if result.returncode != 0:
            raise RuntimeError(result.stdout+result.stderr)
    left,right = [torch.load(SMOKE/name/'resume.pt',map_location='cpu',weights_only=False) for name in ('full','interrupted')]
    from engineering_gate import same
    for key in ('model','optimizer','rng'):
        if key == 'rng':
            if not all(same(left[key][part],right[key][part]) for part in ('cpu','cuda','order','noise','python')):
                raise ValueError('Random state mismatch after resume')
            np.testing.assert_equal(left[key]['numpy'],right[key]['numpy'])
        elif not same(left[key],right[key]):
            raise ValueError(f'Synthetic resume mismatch: {key}')
    for key in ('step','epoch','cursor','stream_trace','selected_model','selected_epoch','history','best'):
        if not same(left['state'][key],right['state'][key]):
            raise ValueError(f'Synthetic history mismatch: {key}')
    deny = []
    for fold, rx, role in [(0,'rtl_2','source_train'),(0,'b200_2','source_train'),(0,'b200_1','source_validation'),(0,'b210_1','dev_report_only')]:
        try:
            source_path(fold,rx,role)
        except PermissionError:
            deny.append(f'{fold}/{rx}/{role}')
        else:
            raise AssertionError('Forbidden source access accepted')
    lrs = [r['lr'] for r in left['state']['stream_trace']]
    assert lrs[19] == .001 and lrs[20] == .001 and lrs[21] < .001
    assert left['state']['selected_epoch'] == min(left['state']['history'],key=lambda r:r['source_val_ce'])['epoch']
    write(HERE/'S46C_SMOKE.json',dict(status='PASS',protocol_sha256=sha(REG), new_fits=0,
        interrupted_after_update=23, recovered_epoch=6,recovered_cursor=3,total_fixture_updates_each_trajectory=28,
        scheduler_warmup_and_cosine_exercised=True, cuda_rng_and_order_noise_exact=True, model_and_optimizer_exact=True,
        batch_cursor_and_history_exact=True, selected_checkpoint_exact=True, denied_before_io=deny,
        scientific_waveform_reads=0, gpu=torch.cuda.get_device_name()))
    print('S46-C formal fit-loop smoke passed: fresh-process mid-epoch restore, warmup and cosine, source-CE checkpoint selection.',flush=True)


def run():
    reg = authorized()
    if read(HERE/'S46C_SMOKE.json')['protocol_sha256'] != sha(REG):
        raise ValueError('The formal loop smoke does not match this protocol')
    for fold in (0,1):
        tr,va = source_data(fold)
        for _,seed in [j for j in JOBS if j[0]==fold]:
            dest = RUNS / f'f{fold}_s{seed}'
            if (dest/'metrics.json').exists():
                existing = read(dest/'metrics.json')
                if existing['model_sha256'] != sha(dest/'model.pt') or existing['history_sha256'] != sha(dest/'history.csv'):
                    raise ValueError('Completed run integrity mismatch')
                continue
            fit(dest,fold,seed,tr,va,reg['recipe'],{'protocol_sha256':sha(REG),'authorization_sha256':sha(AUTH)})
    seal = {}
    for fold,seed in JOBS:
        dest = RUNS / f'f{fold}_s{seed}'
        seal[dest.name] = {n:sha(dest/n) for n in ('model.pt','history.csv','metrics.json','run_config.json')}
    write(HERE/'S46C_SEAL.json',dict(status='ALL_SIX_COMPLETE',protocol_sha256=sha(REG),models=seal,
        optimizer_steps=sum(read(RUNS/name/'metrics.json')['steps'] for name in seal)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','smoke','smoke-worker','run'])
    parser.add_argument('worker',nargs='?')
    args=parser.parse_args()
    if args.action=='smoke-worker':
        if args.worker not in ('full','interrupt','resume'):
            raise ValueError('Unknown fixture worker')
        print(smoke_worker(args.worker),flush=True)
    else:
        {'prepare':prepare,'smoke':smoke,'run':run}[args.action]()
