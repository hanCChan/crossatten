import unittest,tempfile,copy
from pathlib import Path
import continue_run as c


class ContinuationTests(unittest.TestCase):
    def plan(self):
        return dict(core_variants=['no_CFO','no_phase','no_channel','two_view_AWGN'],core_ablation_fits=24,
            BN_GELU_auto_launch=False,final_components_auto_launch=False,deferred_sensitivity_fits=30,
            time_basis_snapshot_sha256='old measurement',code_sha256={'trainer.py':'frozen hash'})

    def test_refreshed_timing_does_not_expand_authority(self):
        a=self.plan();b=copy.deepcopy(a);b['time_basis_snapshot_sha256']='new measurement';c.check_plan(a,b)
        for field,value in [('core_ablation_fits',66),('BN_GELU_auto_launch',True),('code_sha256',{'trainer.py':'changed'})]:
            changed=copy.deepcopy(b);changed[field]=value
            with self.assertRaises(PermissionError):c.check_plan(a,changed)

    def test_failed_parity_does_not_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);c.q.write(p/'ISOLATED_PROFILE.json',dict(status='SOURCE_ONLY_PROFILE_COMPLETE',exact_profiled_update_matches_frozen_A2=False))
            with self.assertRaises(PermissionError):c.check_profile(p)

    def test_profile_integrity_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'timing.csv').write_text('synthetic test only')
            profile=dict(status='SOURCE_ONLY_PROFILE_COMPLETE',exact_profiled_update_matches_frozen_A2=True,no_target_IQ=True,formal_fits_started=0,
                files_sha256={'timing.csv':c.q.digest(p/'timing.csv')})
            c.q.write(p/'ISOLATED_PROFILE.json',profile);c.check_profile(p)
            (p/'timing.csv').write_text('changed')
            with self.assertRaises(PermissionError):c.check_profile(p)


if __name__=='__main__':unittest.main()
