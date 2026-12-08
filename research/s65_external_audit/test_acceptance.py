"""Scientific acceptance regressions: variants cannot inflate independent evidence."""
import unittest
from registry import identity
from export import family_counts


class AcceptanceTests(unittest.TestCase):
    def row(self, method, dataset='TMC', **changes):
        row = dict(dataset=dataset, **identity(method), applicable=True, G1='PASS',G2='PASS',G3='PASS',G4='PASS',G5='PASS')
        row.update(changes)
        return row

    def test_family_merges_and_independent_papers(self):
        rows = [self.row(method) for method in ('Shen-CE','Shen-DANN','FAN','IB-RFF','Ma','Ma-SingleRX','HStem','FR','Long-Patch')]
        self.assertEqual(family_counts(rows)['TMC'],3)
        rows += [self.row('Shen-TIFS22-Triplet-CIS'),self.row('Shen-Length-Versatile-CNN')]
        self.assertEqual(family_counts(rows)['TMC'],5)

    def test_failed_missing_and_inapplicable_evidence_never_counts(self):
        rows = [self.row('FAN',G3='PENDING'),self.row('Ma',G2='FAIL'),self.row('Shen-CE',applicable=False)]
        self.assertEqual(family_counts(rows)['TMC'],0)
        rows.append(self.row('Shen-TIFS22-Triplet-CIS',G2='PASS_WITH_DISCLOSED_ADAPTATION'))
        self.assertEqual(family_counts(rows)['TMC'],1)

    def test_entries_not_pooled_and_unknown_method_rejected(self):
        rows = [self.row('WiSigCNN','ManyRx'),self.row('WiSigCNN','ManySig')]
        self.assertEqual(family_counts(rows)['ManyRx'],1)
        self.assertEqual(family_counts(rows)['ManySig'],1)
        self.assertEqual(family_counts(rows)['TMC'],0)
        with self.assertRaises(ValueError):
            identity('Invented perfect baseline')

    def test_native_score_difference_never_gates_unified_comparison(self):
        row=self.row('Cai-Domain-Invariant-w0','ManySig',published_accuracy_pct=92.5,native_reconstruction_accuracy_pct=81.1944)
        self.assertEqual(family_counts([row])['ManySig'],1)

    def test_trusted_missing_weight_archive_can_be_reused(self):
        row=self.row('WaveMLP','ManySig',G5='PASS_WITH_ARCHIVE_LIMITATION',weights_available=False,target_inference_repeated=False)
        self.assertEqual(family_counts([row])['ManySig'],1)
        row['G5']='PENDING'
        self.assertEqual(family_counts([row])['ManySig'],0)

    def test_source_curve_acceptance_has_no_universal80_90_gate(self):
        from unified_review import source_review
        from pathlib import Path
        import tempfile
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            pd.DataFrame(dict(train_objective=[.4,.2,.1],source_validation_objective=[.3,.2,.19],learning_rate=[.001]*3)).to_csv(folder/'history.csv',index=False)
            result=dict(job=dict(method='Shen-TIFS22-Triplet-CIS',dataset='TIFS22'),validation=dict(accuracy_pct=76.,dominant_fraction=.15,minimum_class_recall=.4),training=dict(accuracy_pct=82.),stop_reason='NATIVE_PATIENCE')
            self.assertEqual(source_review(result,folder)[0],'PASS')
            result['target_accuracy_pct']=10.
            self.assertEqual(source_review(result,folder)[0],'PASS')


if __name__ == '__main__':
    unittest.main()
