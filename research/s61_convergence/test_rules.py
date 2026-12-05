"""No real data is read by these stage-boundary tests."""
from pathlib import Path
import unittest,tempfile
from unittest.mock import patch
import reuse_audit as audit
import converge,confirm
from c61_common import write


class Rules(unittest.TestCase):
    def test_source_failure_is_not_promoted_by_target_score(self):
        self.assertFalse(audit.learning(10,10,2.30258))
        self.assertFalse(audit.learning(99,10,float('nan')))
        self.assertTrue(audit.learning(95,10,.1))

    def test_no_final_search_before_frozen_parents(self):
        with patch.object(converge,'register',return_value={}),patch.object(converge,'parents',side_effect=PermissionError('not sealed')),patch.object(converge.e,'train') as train:
            with self.assertRaises(PermissionError):converge.run_ablations()
            train.assert_not_called()

    def test_protected_gate_needs_complete_comparison_and_explicit_authority(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);write(p/'final.json',dict(status='FROZEN'));write(p/'COMPLETION_CHECK.json',dict(status='INCOMPLETE_BASELINE_QUALIFICATION'))
            write(p/'reg.json',dict(post_freeze_protected_confirmation_authorized=True))
            write(p/'FINAL_CORE_ALL_FITS_SEAL.json',dict(status='ALL_COMPLETE'))
            with patch.object(confirm,'FINAL',p/'final.json'),patch.object(confirm,'OUT',p),patch.object(confirm,'PUB',p),patch.object(confirm,'REG',p/'reg.json'):
                with self.assertRaises(PermissionError):confirm.gate()
                write(p/'COMPLETION_CHECK.json',dict(status='COMPLETE_TABLES'))
                self.assertEqual(confirm.gate()['status'],'FROZEN')
                write(p/'reg.json',dict(post_freeze_protected_confirmation_authorized=False))
                with self.assertRaises(PermissionError):confirm.gate()


if __name__=='__main__':unittest.main()
