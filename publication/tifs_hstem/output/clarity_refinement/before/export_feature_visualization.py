"""Export registered packet-level PCA coordinates, without new basis/seed choices."""
from pathlib import Path
import csv,hashlib,json
from build_tables import HERE,ROOT,read_inputs

def main():
    handoff=ROOT/'FIGURE_HANDOFF';source=handoff/'fig08/pca_packet_coordinates_all24.csv'
    manifest=json.loads((handoff/'MANIFEST.json').read_text(encoding='utf-8'))['files']
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest==manifest['fig08/pca_packet_coordinates_all24.csv']['sha256']
    with source.open(encoding='utf-8') as stream:
        rows=[r for r in csv.DictReader(stream) if (r['fold'],r['seed'])==('0','201') and r['arm'] in ('P0','H0')]
    assert len(rows)==4000 and sum(r['arm']=='P0' for r in rows)==2000
    data,origins=read_inputs();proof=[]
    for arm in ('P0','H0'):
        registered=next(r for r in data['pca']['rows'] if (r['arm'],r['fold'],r['seed'])==(arm,0,201))
        subset=[r for r in rows if r['arm']==arm]
        assert {r['feature_sha256'] for r in subset}=={registered['feature_sha256']}
        frozen=handoff/f'fig08/frozen_features/{arm}_f0_s201.npz'
        assert hashlib.sha256(frozen.read_bytes()).hexdigest()==registered['feature_sha256']
        proof.append(registered)
    target=HERE/'figure_data/pca_packets_f0_s201.csv'
    with target.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    provenance=dict(selection='First registered fold 0 seed 201 for both models; all 2000 source-validation packets each',
        transforms='Previously frozen export: per-packet L2 normalization, mean centering, top-two eigh basis, largest-loading-positive signs',
        coordinate_systems='Independent per model, not directly comparable distances',records=proof,source_csv_sha256=digest,
        exported_csv_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),pca_ledger=origins['pca'],new_inference=0,new_training=0)
    (HERE/'figure_data/pca_packets_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print('4000 registered sample coordinates exported; no inference, fitting or seed selection.')

if __name__=='__main__':main()
