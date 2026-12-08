"""Hash-only verification of frozen fits and already completed protected inference."""
from audit_common import *


def main():
    parent = ROOT/'research/s61_convergence'
    expected_config = read(REGISTRATION)['frozen_HStem_config_sha256']
    if digest(FINAL_CONFIG) != expected_config:
        raise ValueError('Frozen model configuration changed')
    seal = parent/'evidence/FINAL_CORE_ALL_FITS_SEAL.json'
    if digest(seal) != read(REGISTRATION)['frozen_core_seal_sha256']:
        raise ValueError('Original fit seal changed')
    verified = []
    for fit in read(seal)['fits']:
        job_id = fit['job']['id']
        folder = Path('D:/crossatten/.execution-s61/runs')/job_id
        for name, expected in fit['sealed_sha256'].items():
            if digest(folder/name) != expected:
                raise ValueError('Frozen artifact changed: '+job_id+'/'+name)
        verified.append(dict(job_id=job_id, files=len(fit['sealed_sha256']), model_sha256=fit['sealed_sha256']['model.pt']))
    confirmation = parent/'results/PROTECTED_CONFIRMATION'
    marker = confirmation/'COMPLETE.json'
    files = read(marker)['files_sha256']
    for name, expected in files.items():
        if digest(confirmation/name) != expected:
            raise ValueError('Historical protected inference artifact changed: '+name)
    record = dict(status='PASS', time=now(), final_config_sha256=expected_config, core_fit_seal_sha256=digest(seal), frozen_fits_verified=len(verified), fits=verified, protected_confirmation_artifacts_verified=len(files), protected_confirmation_complete_marker_sha256=digest(marker), protected_input_IQ_opened=False, protected_inference_repeated=False, scientific_training_performed=False)
    write(EVIDENCE/'FROZEN_REUSE_VERIFICATION.json',record)
    print('PASS:',len(verified),'frozen fits;',len(files),'protected result artifacts; no protected IQ access',flush=True)


if __name__ == '__main__':
    main()
