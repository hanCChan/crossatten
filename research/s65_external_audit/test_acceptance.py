"""Scientific acceptance regressions: variants cannot inflate independent evidence."""
import unittest
from registry import identity
from export import family_counts


class AcceptanceTests(unittest.TestCase):
    def row(self, method, dataset='TMC', **changes):
        row = dict(dataset=dataset, **identity(method), applicable=True, G1='PASS',G2='PASS',G3='PASS',G4='PASS')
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
        rows.append(self.row('Shen-TIFS22-Triplet-CIS',G2='PASS_ALTERNATE'))
        self.assertEqual(family_counts(rows)['TMC'],1)

    def test_entries_not_pooled_and_unknown_method_rejected(self):
        rows = [self.row('WiSigCNN','ManyRx'),self.row('WiSigCNN','ManySig')]
        self.assertEqual(family_counts(rows)['ManyRx'],1)
        self.assertEqual(family_counts(rows)['ManySig'],1)
        self.assertEqual(family_counts(rows)['TMC'],0)
        with self.assertRaises(ValueError):
            identity('Invented perfect baseline')


if __name__ == '__main__':
    unittest.main()
