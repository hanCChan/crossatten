"""Full native stopping rules, all fixed seeds, durable source-only recovery."""
from audit_common import *
import math
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from data import source_tensors
from shen_tifs22_native import Extractor, KerasRMSprop, triplet_indices, triplet_loss
from native_models import WiSigCNN, LengthVersatileCNN, length_cis, KerasAdam


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build(job):
    if job['method'] == 'Shen-TIFS22-Triplet-CIS':
        return Extractor(job['seed'])
    if job['method'] == 'Shen-Length-Versatile-CNN':
        return LengthVersatileCNN(10, job['seed'])
    if job['method'] == 'WiSigCNN':
        return WiSigCNN(10 if job['dataset'] == 'ManyRx' else 6, job['seed'])
    raise ValueError('Scientific method not audited: ' + job['method'])


@torch.inference_mode()
def features(model, x):
    model.eval()
    return np.concatenate([model(block).cpu().numpy() for block in x.split(128)])


@torch.inference_mode()
def scores(model, job, x):
    model.eval()
    if job['method'] == 'Shen-Length-Versatile-CNN':
        return torch.cat([model(length_cis(block)) for block in x.split(128)])
    return torch.cat([model(block) for block in x.split(128)])


def statistics(y, pred, classes):
    matrix = confusion_matrix(y, pred, labels=np.arange(classes))
    recall = np.divide(matrix.diagonal(), matrix.sum(1), out=np.zeros(classes), where=matrix.sum(1)>0)
    return dict(accuracy_pct=100*float(np.mean(pred == y)), macro_f1_pct=100*f1_score(y, pred, labels=np.arange(classes), average='macro', zero_division=0), dominant_fraction=float(np.bincount(pred, minlength=classes).max()/len(pred)), minimum_class_recall=float(recall.min()), confusion_json=json.dumps(matrix.tolist(), separators=(',', ':')))


def verify_registration():
    registration = read(REGISTRATION)
    for path, expected in registration['scientific_code_sha256'].items():
        if digest(ROOT/path) != expected:
            raise PermissionError('Registered scientific code changed: '+path)
    if digest(FINAL_CONFIG) != registration['frozen_HStem_config_sha256']:
        raise PermissionError('Frozen HStem configuration changed')
    return registration


def train(job):
    verify_registration()
    folder = RUNS/job['id']
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder/'result.json'
    if result_path.exists():
        result = read(result_path)
        if result['job'] != job or result['registration_sha256'] != digest(REGISTRATION):
            raise ValueError('Existing fit belongs to another registration')
        for name, expected in result['sealed_sha256'].items():
            if digest(folder/name) != expected:
                raise ValueError('Sealed fit changed')
        return result
    source, manifest = source_tensors(job)
    setup(job['seed'])
    model = build(job).cuda()
    native_triplet = job['method'] == 'Shen-TIFS22-Triplet-CIS'
    is_wifi = job['method'] == 'WiSigCNN'
    optimizer = KerasRMSprop(model.parameters(), lr=job['lr']) if native_triplet else KerasAdam(model.parameters(), lr=job['lr'])
    rng = np.random.default_rng(job['seed']+653000)
    order = torch.Generator(device='cuda').manual_seed(job['seed']+1)
    noise = torch.Generator(device='cuda').manual_seed(job['seed']+2)
    train_block, valid = source['train'], source['validation']
    classes = 10 if job['dataset'] != 'ManySig' else 6
    if is_wifi:
        counts = torch.bincount(train_block['labels'], minlength=classes)
        weights = counts.max()/counts
    else:
        weights = None
    validation_rng = np.random.default_rng(job['seed']+654000)
    validation_triplets = [triplet_indices(valid['y'], validation_rng, 32) for _ in range(max(1, len(valid['y'])//32))] if native_triplet else []
    history, best, best_loss, best_epoch, lr_wait = [], None, float('inf'), 0, 0
    config = dict(job=job, registration_sha256=digest(REGISTRATION), source_manifest_sha256=digest(manifest), parameters=sum(parameter.numel() for parameter in model.parameters()), precision='FP32, TF32 disabled')
    resume = folder/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError('Recovery configuration differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng']
        order.set_state(state['order'])
        noise.set_state(state['noise'])
        torch.set_rng_state(state['torch_cpu'])
        torch.cuda.set_rng_state_all(state['torch_cuda'])
        history, best, best_loss, best_epoch, lr_wait = [state[key] for key in ('history', 'best', 'best_loss', 'best_epoch', 'lr_wait')]
        del state
    else:
        write(folder/'config.json', config)
    steps = len(train_block['y'])//job['batch'] if native_triplet else math.ceil(len(train_block['y'])/job['batch'])
    started_all = time.perf_counter()
    for epoch in range(len(history)+1, job['epochs']+1):
        if epoch > 1 and epoch-1-best_epoch >= job['patience']:
            break
        started = time.perf_counter()
        model.train()
        losses = []
        if native_triplet:
            for _ in range(steps):
                indices = triplet_indices(train_block['y'], rng, job['batch'])
                embedding = model(train_block['noisy'][np.concatenate(indices)])
                loss = triplet_loss(*embedding.chunk(3))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite native triplet objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if epoch == 1 and not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None):
                    raise FloatingPointError('Nonfinite training gradient')
                optimizer.step()
                losses.append(float(loss.detach()))
        else:
            for indices in torch.randperm(len(train_block['y']), generator=order, device='cuda').split(job['batch']):
                x, y = train_block['x'][indices], train_block['labels'][indices]
                if is_wifi:
                    logits = model(x)
                    loss = (F.cross_entropy(logits, y, reduction='none')*weights[y]).mean()+model.regularization()
                else:
                    snr = 39*torch.rand((len(x),1,1), device='cuda', generator=noise)
                    scale = ((x[:,0].square()+x[:,1].square()).mean(-1)[:,None,None]/(2*10**(snr/10))).sqrt()
                    noisy = x+scale*torch.randn(x.shape, device='cuda', generator=noise)
                    loss = F.cross_entropy(model(length_cis(noisy)), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite classification objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            if native_triplet:
                validation_loss = float(np.mean([float(triplet_loss(*model(valid['noisy'][np.concatenate(indices)]).chunk(3))) for indices in validation_triplets]))
                validation_accuracy = None
            else:
                logits = scores(model, job, valid['x'])
                validation_loss = float(F.cross_entropy(logits, valid['labels']))
                if is_wifi:
                    validation_loss += float(model.regularization())
                validation_accuracy = 100*float((logits.argmax(1)==valid['labels']).float().mean())
        if validation_loss < best_loss:
            best, best_loss, best_epoch, lr_wait = cpu_state(model), validation_loss, epoch, 0
        else:
            lr_wait += 1
            if job['lr_patience'] and lr_wait >= job['lr_patience']:
                optimizer.param_groups[0]['lr'] *= job['lr_factor']
                lr_wait = 0
        history.append(dict(epoch=epoch, updates=epoch*steps, train_objective=float(np.mean(losses)), source_validation_objective=validation_loss, source_validation_accuracy_pct=validation_accuracy, selected_epoch_so_far=best_epoch, learning_rate=optimizer.param_groups[0]['lr'], epoch_wall_seconds=time.perf_counter()-started, time=now()))
        write_csv(folder/'history.csv', history)
        atomic_torch(resume, dict(config=config, model=cpu_state(model), optimizer=optimizer.state_dict(), rng=rng.bit_generator.state, order=order.get_state(), noise=noise.get_state(), torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all(), history=history, best=best, best_loss=best_loss, best_epoch=best_epoch, lr_wait=lr_wait))
        status('SOURCE_TRAINING', job_id=job['id'], epoch=epoch, maximum_epochs=job['epochs'], validation_objective=validation_loss)
        if epoch == 1 or epoch % 10 == 0:
            print(now(), job['id'], epoch, 'source_loss', round(validation_loss, 6), 'source_acc', validation_accuracy, flush=True)
    model.load_state_dict(best)
    if native_triplet:
        knn = KNeighborsClassifier(n_neighbors=15, metric='euclidean', n_jobs=2)
        train_features = features(model, train_block['clean'])
        knn.fit(train_features, train_block['y'])
        prediction = knn.predict(features(model, valid['clean']))
        training_prediction = knn.predict(train_features)
    else:
        prediction = scores(model, job, valid['x']).argmax(1).cpu().numpy()
        training_prediction = scores(model, job, train_block['x']).argmax(1).cpu().numpy()
    valid_stats = statistics(valid['y'], prediction, classes)
    train_stats = statistics(train_block['y'], training_prediction, classes)
    # These predeclared diagnostics supplement native stopping; >15% is never sufficient.
    g3 = valid_stats['accuracy_pct'] >= 80 and valid_stats['dominant_fraction'] < .5 and valid_stats['minimum_class_recall'] >= .5 and train_stats['accuracy_pct'] >= 90
    atomic_torch(folder/'model.pt', best)
    np.savez_compressed(folder/'source_predictions.npz', y=valid['y'], pred=prediction, ids=valid['ids'], rx=valid['rx'])
    result = dict(status='COMPLETE', job=job, registration_sha256=digest(REGISTRATION), epochs_completed=len(history), selected_epoch=best_epoch, selected_source_objective=best_loss, actual_updates=steps*len(history), parameters=config['parameters'], training=train_stats, validation=valid_stats, G3_diagnostic_pass=bool(g3), G3_requires_curve_review=True, stop_reason='NATIVE_PATIENCE' if len(history)<job['epochs'] else 'NATIVE_MAXIMUM', current_process_wall_seconds=time.perf_counter()-started_all, no_target_access=True, sealed_sha256={name:digest(folder/name) for name in ('model.pt', 'history.csv', 'config.json', 'source_predictions.npz')})
    write(result_path, result)
    print(now(), 'SOURCE_FIT_COMPLETE', job['id'], 'validation', valid_stats['accuracy_pct'], 'diagnostic', g3, flush=True)
    return result
