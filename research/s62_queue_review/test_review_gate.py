import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import qreview_common as q
import slim_runner


class ReviewTests(unittest.TestCase):
    def test_missing_review_denies_formal_entry(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(q,'DECISION',Path(tmp)/'missing.json'):
            with self.assertRaises(PermissionError):slim_runner.main()

    def test_review_binds_exact_current_plan_and_authority(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);plan=p/'plan.json';decision=p/'decision.json';q.write(plan,dict(core_variants=['no_CFO']))
            with patch.object(q,'PLAN',plan),patch.object(q,'DECISION',decision):
                q.write(decision,dict(status='REVIEW_REQUIRED'))
                with self.assertRaises(PermissionError):q.require_review()
                q.write(decision,dict(status='APPROVED',approved_plan_sha256=q.digest(plan),user_authority='synthetic test-only approval'))
                self.assertEqual(q.require_review()['status'],'APPROVED')
                q.write(plan,dict(core_variants=['MHA0']))
                with self.assertRaises(PermissionError):q.require_review()

    def test_runtime_adapter_restores_and_excludes_sensitivity(self):
        import types
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);parent=p/'old/evidence/CONVERGENCE_REGISTRATION_v2.json';q.write(parent,dict(frozen=True))
            plan=p/'plan.json';decision=p/'decision.json'
            q.write(plan,dict(previous_S61_registration_sha256=q.digest(parent),code_sha256={},core_variants=['no_CFO','no_phase','no_channel','two_view_AWGN'],deferred_sensitivity=['MHA0','MHA1','MHA3','token16','token64']))
            q.write(decision,dict(status='APPROVED',approved_plan_sha256=q.digest(plan),user_authority='synthetic test-only approval'))
            q.write(p/'pub/ISOLATED_PROFILE.json',dict(status='SOURCE_ONLY_PROFILE_COMPLETE'))
            variants={k:{} for k in ['no_CFO','no_phase','no_channel','two_view_AWGN','no_BN','no_GELU','MHA0','MHA1','MHA3','token16','token64']}
            original=lambda x:None;original_freeze=lambda phase,jobs:dict(jobs=jobs)
            c=types.SimpleNamespace(VARIANTS=variants,final_components=original,PUB=p/'phases');e=types.SimpleNamespace(freeze=original_freeze)
            with patch.object(q,'PLAN',plan),patch.object(q,'DECISION',decision),patch.object(slim_runner,'PLAN',plan),patch.object(slim_runner,'DECISION',decision),patch.object(slim_runner,'OLD',p/'old'),patch.object(slim_runner,'PUB',p/'pub'):
                with slim_runner.reviewed_scope(c,e):
                    self.assertEqual(len(c.VARIANTS),4);self.assertNotIn('no_BN',c.VARIANTS);self.assertNotIn('MHA0',c.VARIANTS)
                    c.final_components(dict(config=dict(augmentation='A2')))
                    phase=e.freeze('CORE',[])
                    self.assertEqual(phase['scope_amendment_sha256'],q.digest(p/'pub/APPROVED_SCOPE_AMENDMENT.json'))
                    self.assertFalse(phase['BN_GELU_auto_launch'])
                    # An already registered phase cannot be silently relabeled to the new scope.
                    q.write(p/'phases/OLD_REGISTRATION.json',dict(jobs=[]))
                    with self.assertRaises(PermissionError):e.freeze('OLD',[])
                    self.assertEqual(q.read(p/'phases/OLD_REGISTRATION.json'),dict(jobs=[]))
                self.assertIs(c.VARIANTS,variants);self.assertIs(c.final_components,original);self.assertIs(e.freeze,original_freeze)


if __name__=='__main__':unittest.main()
