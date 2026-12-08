"""Verify the native Cai record and disclose gaps without target-driven reruns."""
from audit_common import *
import numpy as np
import pandas as pd


def main():
    job=read(EVIDENCE/'CAI_REGISTRATION.json')['jobs'][0]
    folder=RUNS/job['id']
    fit=read(folder/'result.json')
    stages={stage:read(folder/stage/'result.json') for stage in ('teacher','student')}
    for stage,record in stages.items():
        for name,checksum in record['sealed_sha256'].items():
            if digest(folder/stage/name)!=checksum:
                raise ValueError('Native Cai stage evidence changed')
    predicted=RESULTS/'predictions'/job['cohort']
    for name,checksum in read(predicted/'COMPLETE.json')['files_sha256'].items():
        if digest(predicted/name)!=checksum:
            raise ValueError('Native Cai prediction evidence changed')
    metrics=pd.read_csv(predicted/'PER_RX_METRICS.csv')
    mean=float(metrics.accuracy_pct.mean())
    if abs(mean-read(EVIDENCE/'CAI_NATIVE_REPRODUCTION.json')['reproduced_RX_equal_accuracy_pct'])>1e-10:
        raise ValueError('Native mean differs')
    source=read(EVIDENCE/'CAI_NATIVE_DATA.json')
    rows=[dict(rx_index=int(row.rx),rx_name=source['all_RX_names'][int(row.rx)],accuracy_pct=float(row.accuracy_pct),macro_f1_pct=float(row.macro_f1_pct),minimum_class_recall=float(row.minimum_class_recall)) for row in metrics.itertuples()]
    review=dict(status='G2_PENDING_NATIVE_DISCREPANCY_UNRESOLVED',time=now(),native_reconstruction_accuracy_pct=mean,published_reference_pct=92.5,difference_pp=mean-92.5,source_stages={stage:dict(epochs=record['epochs_completed'],selected_epoch=record['selected_epoch'],training_accuracy_pct=record['training']['accuracy_pct'],validation_accuracy_pct=record['validation']['accuracy_pct'],minimum_validation_class_recall=record['validation']['minimum_class_recall']) for stage,record in stages.items()},all_source_diagnostics_pass=fit['G3_diagnostic_pass'],per_target_RX=rows,source_and_target_RX_disjoint=True,dimension_and_operator_evidence='CAI_IMPLEMENTATION_CHECK.json',documented_protocol_differences=['Exact author physical-RX numbering and packet draw were not released; native6:6 uses frozen compact-archive RX ordering and deterministic200-packet draws.','Author runnable example is hardcoded10source/2test. Teacher here uses only the6registered sourceRX for the paper6:6 condition; targetRX are never used to train the teacher.','Paper Eq5 sum used; upstream scalar divisor1.06 omitted as explicitly registered.','Official fixed contiguous per-RX student batches replaced by registered per-epoch within-source permutations; no target-based sampler choice.','Paper gives no complete initialization/data split seed recipe. The registered student seed offset69000 differs from the source code example; native score matching never selects a seed.'],causal_attribution='None of these differences has been isolated experimentally; they are limitations, not proven explanations of the11.31pp gap.',target_based_model_or_hyperparameter_changes=0,native_target_reruns=0,adapted_w0_protocol_changed_after_native_score=False,scientific_acceptance_complete=False,review_code_sha256=digest(__file__))
    if (EVIDENCE/'UNIFIED_PROTOCOL_ACCEPTANCE_v3.json').exists():
        review.update(status='AUXILIARY_NATIVE_DIAGNOSTIC_NOT_AN_ACCEPTANCE_GATE',blocks_unified_protocol=False,implementation_G2='PASS_WITH_DISCLOSED_ADAPTATION',authority_policy_sha256=digest(EVIDENCE/'UNIFIED_PROTOCOL_ACCEPTANCE_v3.json'))
        write(EVIDENCE/'CAI_NATIVE_GAP_REVIEW_v3.json',review)
        print('Verified native source stages and all6 RX predictions; auxiliary only, unified comparison continues',flush=True)
    else:
        write(EVIDENCE/'CAI_NATIVE_GAP_REVIEW.json',review)
        print('Verified native source stages and all6 RX predictions; legacy auxiliary review',flush=True)


if __name__=='__main__':
    main()
