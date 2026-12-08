"""Predeclare complete cohorts before any new scientific optimizer update."""
from audit_common import *
from registry import create
import subprocess


def jobs():
    planned = []
    # Highest priority is the corrected native extractor on its own benchmark.
    for seed in (5101, 5102, 5103):
        planned.append(dict(method='Shen-TIFS22-Triplet-CIS', dataset='TIFS22', fold=0, seed=seed, batch=32, epochs=1000, patience=20, lr=.001, lr_patience=10, lr_factor=.2))
    for dataset in ('ManyRx', 'ManySig'):
        for fold in range(4):
            for seed in (2023, 2024, 2025):
                planned.append(dict(method='WiSigCNN', dataset=dataset, fold=fold, seed=seed, batch=32, epochs=100, patience=5, lr=.0005, lr_patience=None, lr_factor=1.))
    for dataset, folds, seeds in [('TIFS22', (0,), (5101,5102,5103)), ('Fed_N210_to_RTL', (0,), (201,202,203)), ('Fed_RTL_to_N210', (0,), (201,202,203)), ('TMC', (0,1), (201,202,203))]:
        for fold in folds:
            for seed in seeds:
                planned.append(dict(method='Shen-Length-Versatile-CNN', dataset=dataset, fold=fold, seed=seed, batch=32, epochs=500, patience=10, lr=.001, lr_patience=5, lr_factor=.2))
    for job in planned:
        job['id'] = f"{job['method']}_{job['dataset']}_f{job['fold']}_s{job['seed']}"
        job['cohort'] = job['method']+'_'+('Federated' if job['dataset'].startswith('Fed_') else job['dataset'])
    return planned


def main():
    if REGISTRATION.exists():
        from train import verify_registration
        verify_registration()
        print('Existing registration verified')
        return
    engineering = read(EVIDENCE/'ENGINEERING.json')
    if engineering['status'] != 'PASS':
        raise PermissionError('Native operator checks must pass first')
    for name in ('audit_common.py', 'native_models.py', 'shen_tifs22_native.py'):
        if engineering['code_sha256'][name] != digest(HERE/name):
            raise PermissionError('Model changed after numerical checks')
    create()
    paths = [HERE/name for name in ('audit_common.py', 'native_models.py', 'shen_tifs22_native.py', 'data.py', 'train.py', 'register.py')]
    dependencies = read(ROOT/'research/s61_convergence/evidence/CONVERGENCE_REGISTRATION_v2.json')['code_sha256']
    fingerprint = {path.relative_to(ROOT).as_posix():digest(path) for path in paths}
    fingerprint.update({Path(path).relative_to(ROOT).as_posix():expected for path,expected in dependencies.items() if Path(path).name in ('cohort_data.py','alignment.py','core_models.py')})
    registration = dict(status='FROZEN', registered_at=now(), authority_sha256=digest(AUTHORITY), latest_user_hardware_instruction='Local RTX4060 only; A100 retired', minimum_independent_families=5, counts_are_paper_families=True, jobs=jobs(), maximum_fits=len(jobs()), selection='source only; earliest strict minimum native validation objective', source_diagnostics='validation>=80%, training>=90%, all-class recall>=50%, dominant prediction<50%; curve review also required', native_training_limits_preserved=True, frozen_HStem_config_sha256=digest(FINAL_CONFIG), frozen_core_seal_sha256=digest(ROOT/'research/s61_convergence/evidence/FINAL_CORE_ALL_FITS_SEAL.json'), engineering_sha256=digest(EVIDENCE/'ENGINEERING.json'), scientific_code_sha256=fingerprint, target_policy='no target IQ until every seed/direction in the registered method/dataset cohort is sealed; no score-driven tuning', length_protocol_adaptation='250kHz input from deterministic scipy resample_poly(1,4); existing devices and SF only; official FCN and online0..39dB AWGN', triplet_protocol_adaptation='source-only closed-set training/enrollment replaces devices1..30 pretraining; fixed source validation triplets; no mutable shared-generator data leak; native1000/20 stopping', qualification='G0 is diagnostic only. Count a family only with applicable G1, G2 or disclosed sufficient substitute, reviewed G3, complete G4.', protected_RX='already evaluated historically; hash verification/reuse only, no reopening')
    immutable(REGISTRATION, registration)
    write(EVIDENCE/'EXECUTION_ENVIRONMENT.json', dict(time=now(), git_head=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(), gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'], text=True).strip()))
    print('Registered', len(registration['jobs']), 'native fits, no training started', flush=True)


if __name__ == '__main__':
    main()
