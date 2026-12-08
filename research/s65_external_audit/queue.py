"""Single local GPU. A fit failure is recorded without cancelling independent cohorts."""
from common import *
import argparse
import traceback
import threading
from contextlib import contextmanager


@contextmanager
def exclusive():
    EXEC.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (EXEC/'queue.lock').open('a+b') as handle:
        if handle.seek(0,2) == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only-cohort', default=None)
    args = parser.parse_args()
    from train import train, verify_registration, torch
    from evaluate import evaluate
    registration = verify_registration()
    jobs = registration['jobs']
    if args.only_cohort:
        jobs = [job for job in jobs if job['cohort'] == args.only_cohort]
        if not jobs:
            raise ValueError('Unknown cohort')
    with exclusive():
        sys.path.insert(0, str(ROOT/'research/s62_queue_review'))
        import keep_awake
        keep_awake.EXEC = EXEC
        threading.Thread(target=keep_awake.main, args=(os.getpid(),), daemon=True).start()
        failures = []
        for job in jobs:
            try:
                status('PREPARING_SOURCE', job_id=job['id'], total_registered=len(jobs))
                train(job)
            except Exception:
                failure = dict(time=now(), job=job, stage='SOURCE_TRAINING', traceback=traceback.format_exc())
                failures.append(failure)
                write(EXEC/'failures'/(job['id']+'.json'), failure)
                print('FIT_FAILED', job['id'], failure['traceback'], flush=True)
            finally:
                torch.cuda.empty_cache()
            cohort_jobs = [candidate for candidate in registration['jobs'] if candidate['cohort'] == job['cohort']]
            if job == cohort_jobs[-1] and all((RUNS/candidate['id']/'result.json').exists() for candidate in cohort_jobs):
                try:
                    status('EVALUATING_SEALED_COHORT', cohort=job['cohort'])
                    evaluate(job['cohort'])
                except Exception:
                    failure = dict(time=now(), cohort=job['cohort'], stage='FIXED_TARGET_EVALUATION', traceback=traceback.format_exc())
                    failures.append(failure)
                    write(EXEC/'failures'/(job['cohort']+'_evaluation.json'), failure)
                    print('EVALUATION_FAILED', job['cohort'], failure['traceback'], flush=True)
        from export import export
        export()
        status('REGISTERED_QUEUE_FINISHED_ACCEPTANCE_SEPARATE', fits_complete=sum((RUNS/job['id']/'result.json').exists() for job in jobs), fits_registered=len(jobs), failures=len(failures), scientific_acceptance_complete=False)


if __name__ == '__main__':
    main()
