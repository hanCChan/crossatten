"""Safety/analysis tests; all fixtures synthetic, no study results or target IQ written."""
from pathlib import Path
import sys,unittest,tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/s60_depth'))
import study
import reporting
sys.path.insert(0,str(ROOT/'research/s60_external'))
import external
import pandas as pd


class ProtocolTests(unittest.TestCase):
    def test_factorial_pairing_and_signs(self):
        records=[]
        for seed,offset in [(201,0),(202,1)]:
            for (arm,recipe),v in {('H4','A'):80,('H4','A2'):90,('FR','A'):70,('FR','A2'):75}.items():
                records.append(dict(fold=0,seed=seed,rx='synthetic',arm=arm,recipe=recipe,accuracy_pct=v+offset))
        frame=pd.DataFrame(records).sample(frac=1,random_state=1)
        effects=reporting.factorial_effects(frame)
        self.assertTrue((effects.structure_A2==15).all())
        self.assertTrue((effects.training_H==10).all())
        self.assertTrue((effects.training_FR==5).all())
        self.assertTrue((effects.interaction==5).all())
        with self.assertRaises(AssertionError):reporting.factorial_effects(frame.iloc[1:])

    def test_depth_can_choose_non_four_and_uses_worst_rx(self):
        rows=[dict(arm='H2',accuracy_pct=89,worst_rx_accuracy_pct=85),
              dict(arm='H3',accuracy_pct=90,worst_rx_accuracy_pct=85),
              dict(arm='H4',accuracy_pct=90.1,worst_rx_accuracy_pct=82),
              dict(arm='H5',accuracy_pct=90,worst_rx_accuracy_pct=85)]
        cost=pd.DataFrame([dict(arm=f'H{k}',p50_batch_ms=v,parameters=133000) for k,v in [(2,1),(3,3),(4,2),(5,4)]]).set_index('arm')
        self.assertEqual(reporting.select_depth(rows,cost)['arm'],'H3')

    def test_parent_seal_does_not_unlock_new_study_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(study,'verified_plan',return_value={'jobs':[]}),patch.object(study,'PUB',Path(folder)),patch.object(study.old,'target_data',side_effect=AssertionError('IQ read')) as iq:
                for phase in ('B','C'):
                    with self.assertRaises(PermissionError):study.target(phase,0)
                iq.assert_not_called()
            with patch.object(external,'verified_plan',return_value={'jobs':[]}),patch.object(external,'SEAL',Path(folder)/'missing.json'),patch.object(external.h5py,'File',side_effect=AssertionError('IQ read')) as iq:
                with self.assertRaises(PermissionError):external.target('N210_to_RTL')
                iq.assert_not_called()


if __name__=='__main__':unittest.main()
