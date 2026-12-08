"""Resume the registered LoRa queue with its own evaluation provenance.

The original runner pins train.REGISTRATION but leaves evaluate.REGISTRATION
pointing at the older 42-fit plan. Correct that orchestration binding without
changing any registered model, loss, optimizer, data, or checkpoint.
"""
from audit_common import *
import run_lora_supplement as runner

ORIGINAL_INSTALL = runner.install_adapters
RECORD = EVIDENCE / 'LORA_EVALUATION_BINDING_REPAIR.json'


def install_adapters():
    training, evaluation = ORIGINAL_INSTALL()
    evaluation.REGISTRATION = runner.PLAN
    if training.REGISTRATION != runner.PLAN or evaluation.REGISTRATION != runner.PLAN:
        raise ValueError('Supplemental training/evaluation registration differs')
    return training, evaluation


def main():
    runner.verify()
    provenance = dict(
        status='ORCHESTRATION_BINDING_CORRECTED',
        registration_sha256=digest(runner.PLAN),
        wrapper_sha256=digest(__file__),
        original_runner_sha256=digest(HERE/'run_lora_supplement.py'),
        original_evaluator_sha256=digest(HERE/'evaluate.py'),
        issue='Evaluator compared supplemental fits with the original main-queue registration hash.',
        correction='Bind evaluate.REGISTRATION to LORA_SUPPLEMENT_REGISTRATION.json before cohort verification.',
        scientific_configuration_changed=False,
        existing_predictions_modified=False,
        source_target_access_policy_changed=False,
    )
    if RECORD.exists():
        if read(RECORD) != provenance:
            raise ValueError('Preserve evaluation binding repair provenance')
    else:
        immutable(RECORD, provenance)
    runner.install_adapters = install_adapters
    runner.main()


if __name__ == '__main__':
    main()
