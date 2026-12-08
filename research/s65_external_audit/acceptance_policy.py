"""User-corrected unified-protocol acceptance; publication scores never gate it."""
from audit_common import *

POLICY=EVIDENCE/'UNIFIED_PROTOCOL_ACCEPTANCE_v3.json'
AUTHORITY_V3=Path('C:/Users/HanChengcheng/.codex/attachments/5a751285-0fa0-44b0-9adf-4417b192b87d/已粘贴的文本.txt')
ACCEPTED=('PASS','PASS_WITH_DISCLOSED_ADAPTATION','PASS_WITH_ARCHIVE_LIMITATION')


def create():
    if POLICY.exists():
        record=read(POLICY)
        if record['authority_sha256']!=digest(AUTHORITY_V3):
            raise ValueError('Latest user authority changed')
        return record
    record=dict(version=3,status='AUTHORIZED_UNIFIED_PROTOCOL_ACCEPTANCE',time=now(),authority_path=str(AUTHORITY_V3),authority_sha256=digest(AUTHORITY_V3),supersedes='Earlier G0-G4 qualification mapping and native-score/author-checkpoint requirements; original registrations/results/seals remain unchanged.',gates={'G1':'Applicability under the fixed source/target access restrictions','G2':'Correct core network, losses and signal processing; necessary adaptations disclosed','G3':'Reasonable optimization budget, source diagnostics and complete failure/seed retention; evident collapse cannot be described as a trained strong classifier','G4':'Same source train/validation packet split, target RX/test packets/classes and metric definitions','G5':'Archive code, configurations, logs, predictions and available weights; trusted historical results may be reused with missing weights explicitly disclosed'},minimum_independent_external_families_per_entry=5,internal_controls_excluded=True,merge_FAN_IBRFF=True,merge_Shen_CE_DANN=True,native_published_accuracy_is_acceptance_gate=False,native_reconstruction_is_auxiliary=True,published_reference_is_main_comparison_only_if_protocol_identical=True,universal_source_accuracy_thresholds_are_acceptance_gates=False,existing_80pct_validation_90pct_training_flags='Retain as diagnostics; not sufficient or universally necessary proof of convergence.',historical_reuse=dict(required=['prediction evidence','configurations','training logs','traceable fixed split/protocol','recomputed fixed-class metrics'],missing_weights='Disclose separately; no unconditional refits, no claim of repeated inference'),repair_budget=dict(FCN_short_probes_completed=6,FCN_further_learning_rate_grid_authorized_by_default=False,Ma_further_score_matching_grid_authorized_by_default=False,scope='Only actual implementation, leakage, preprocessing, mathematical or evaluation errors justify affected-cohort repairs'),Cai=dict(student_features=512,teacher_features=256,MSE_and_CORAL_required=True,registered_24_unified_protocol_fits_continue=True,unreleased_author_RX_and_packet_mapping_disclosed=True,native_81_19_vs_92_5_difference_blocks_main_experiment=False),native_frontends='Allow own FFT/CIS/spectrogram/equalization when computed only from permitted per-packet information; no extra target statistics.',HStem_A2_FR_and_completed_weights_frozen=True,protected_RX='Verify and reuse existing confirmation; no new protected IQ access.',paper_writing=False,pdf_compilation=False,paper_artwork=False)
    immutable(POLICY,record)
    return record


if __name__=='__main__':
    create()
