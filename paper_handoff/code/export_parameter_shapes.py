"""Read frozen CPU state dictionaries only; no model construction or inference."""
import csv,json,hashlib
from pathlib import Path
import torch

OUT=Path(__file__).resolve().parents[1]
meta=json.loads((OUT/'data/HANDOFF_DATA.json').read_text(encoding='utf-8'))['model_metadata']['models']
fits=json.loads((OUT/'sources/research/s61_convergence/evidence/FINAL_CORE_ALL_FITS_SEAL.json').read_text(encoding='utf-8'))['fits']
result=[]
for dataset,model in meta.items():
    fit=next(f for f in fits if f['sealed_sha256']['model.pt']==model['checkpoint_sha256'])
    choices=[fit.get('reused_origin',''),fit['job'].get('reuse_checkpoint',''),str(Path('D:/crossatten/.execution-s61/runs')/fit['job']['id']/'model.pt')]
    path=next(Path(p) for p in choices if p and Path(p).is_file())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==model['checkpoint_sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    total=0
    for name,tensor in state.items():
        buffer=name.endswith(('running_mean','running_var','num_batches_tracked'))
        count=tensor.numel();total+=0 if buffer else count
        result.append(dict(dataset=dataset,name=name,shape='x'.join(map(str,tensor.shape)) or 'scalar',
                           elements=count,kind='buffer' if buffer else 'parameter',checkpoint_sha256=model['checkpoint_sha256']))
    assert total==model['parameters'],(dataset,total,model['parameters'])
with (OUT/'data/ACTUAL_PARAMETER_SHAPES.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(result[0]),lineterminator='\n');writer.writeheader();writer.writerows(result)
print('Frozen CPU state-dictionary parameter counts agree for TMC, ManyRx and ManySig; no GPU used.')
