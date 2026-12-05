"""Cross-check published evidence and proposed roles without opening target IQ."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    e=HERE/'evidence'
    def read_csv(p): return list(csv.DictReader(p.open(encoding='utf-8')))
    a=json.loads((e/'AUDIT_RESULTS.json').read_text())
    m=json.loads((e/'ARCHIVE_MANIFEST.json').read_text())
    packets=read_csv(e/'PACKET_HASH_LEDGER.csv')
    coverage=read_csv(e/'FILE_LABEL_COVERAGE.csv')
    matrix=read_csv(HERE/'TX_RX_COVERAGE.csv')
    physical=read_csv(e/'PHYSICAL_RX_COVERAGE.csv')
    assert m['complete'] and len(m['members'])==13
    assert sum(x['bytes'] for x in m['members'])==16387027456
    assert len(packets)==a['total_packets']==125000
    assert len({(r['file'],r['hdf_row']) for r in packets})==len(packets)
    for field in ('iq_float64_sha256','iq_float32_sha256'):
        assert len({r[field] for r in packets})==125000
    observed=Counter((r['file'],r['raw_label']) for r in packets)
    assert dict(observed)=={(r['file'],r['raw_label']):int(r['packets']) for r in coverage}
    assert len(matrix)==len(physical)==60
    assert sum(sum(int(v) for k,v in r.items() if k.endswith('_packets')) for r in matrix)==125000
    rxnames=('PLUTO','B200_mini','B200','B210','N210','RTL')
    assert {rx:sum(int(r[rx]) for r in physical) for rx in rxnames}=={
        'PLUTO':10000,'B200_mini':20000,'B200':30000,'B210':40000,'N210':20000,'RTL':5000}
    for r in physical:
        truth=next(x for x in matrix if x['physical_tx_paper_inventory']==r['physical_tx'])
        for rx in rxnames:
            fields=[f'N210_{loc}_packets' for loc in 'ABCD'] if rx=='N210' else [rx+'_train_packets',rx+'_test_packets']
            assert int(r[rx])==sum(int(truth[k]) for k in fields)
    assert sum(int(r['N210'])>0 and int(r['RTL'])>0 for r in physical)==10
    assert not any(all(int(r[rx])>0 for rx in rxnames) for r in physical)
    proposed=read_csv(e/'PROPOSED_ROW_ROLES.csv')
    assert len(proposed)==10000
    roles=defaultdict(set)
    for r in proposed:
        roles[r['file'],r['proposed_global_role']].add(r['hdf_row'])
        assert observed[r['file'],r['raw_label']]==500
    packets_lookup={(r['file'],r['hdf_row']):r for r in packets}
    for r in proposed:
        assert packets_lookup[r['file'],r['hdf_row']]['iq_float32_sha256']==r['iq_float32_sha256']
    for file in ('test/n210_A_test.h5','test/rtl_test.h5'):
        tr,va,te=[roles[file,r] for r in ('source_train','source_validation','held_out_test')]
        assert (len(tr),len(va),len(te))==(1600,400,3000)
        assert not tr&va and not tr&te and not va&te and len(tr|va|te)==5000
    assert a['Confirm_IQ_access'] is False and a['protected_IQ_access'] is False
    assert a['models_loaded']==0 and not a['training_started'] and not a['target_predictions_computed']
    assert a['format_all_finite'] and a['zero_rows']==0 and not a['duplicate_groups'] and not a['cross_study_duplicate_groups']
    assert sum(x['rows'] for x in a['prior_comparison_sources'])==44000
    for name in ('DATA_AUDIT.md','IQ_FORMAT_AUDIT.md','SPLIT_PROTOCOL.md','DATA_INTEGRITY_REPORT.md'):
        text=(HERE/name).read_text(encoding='utf-8')
        assert '\ufffd' not in text and len(text)>500
    result={'status':'PASS','packet_count':125000,'physical_tx_inventory_count':60,
        'physical_rx_inventory_count':6,'shared_closed_set_tx':10,'global_row_roles_disjoint':True,
        'target_model_predictions':0,'formal_training_started':False,
        'limits':['paper inventory is not serial-number evidence','source validation is not independent RX',
                  'no event timestamp proof','no classifier outcome accessed']}
    (e/'VERIFICATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
