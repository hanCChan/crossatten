"""Resumable S59-B orchestration: all fits, seal, unified evaluation, cost, report, publish."""
import traceback
import s59
import results_s59


def run():
    try:
        with s59.exclusive():
            s59.verified_plan()
            s59.write(s59.EXEC/'RUNNER_STATUS.json',dict(status='TRAINING',started_or_resumed_at=s59.now(),
                registration_sha256=s59.digest(s59.REG),formal_fits=24))
            s59.fit_all()
            s59.write(s59.EXEC/'RUNNER_STATUS.json',dict(status='EVALUATING_ALL_SEALED_MODELS',time=s59.now()))
            results_s59.all_results()
            s59.write(s59.EXEC/'RUNNER_STATUS.json',dict(status='COMPLETE',time=s59.now()))
    except BaseException as exc:
        s59.write(s59.EXEC/'RUNNER_ERROR.json',dict(time=s59.now(),exception=type(exc).__name__,traceback=traceback.format_exc()))
        s59.write(s59.EXEC/'RUNNER_STATUS.json',dict(status='STOPPED_ERROR_RESUMABLE',time=s59.now(),exception=type(exc).__name__))
        raise


if __name__=='__main__':run()
