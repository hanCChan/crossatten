"""Evaluate every fixed Ma seed after the complete source cohort is sealed."""
from audit_common import *
import numpy as np
import torch
from ma_repair import MA_REG,register,implementation,clean_logits
from train import setup,statistics


def main():
    registration=register()
    jobs=registration['jobs']
    fits=[]
    for job in jobs:
        result=read(RUNS/job['id']/'result.json')
        if result['registration_sha256']!=digest(MA_REG):
            raise ValueError('Ma source result scope mismatch')
        for name,expected in result['sealed_sha256'].items():
            if digest(RUNS/job['id']/name)!=expected:
                raise ValueError('Ma source artifact changed')
        fits.append(result)
    seal=EVIDENCE/'seals/Ma-Siamese-NativeValidation_TIFS22.json'
    immutable(seal,dict(status='ALL_COMPLETE',registration_sha256=digest(MA_REG),jobs=[job['id'] for job in jobs],result_sha256={job['id']:digest(RUNS/job['id']/'result.json') for job in jobs}))
    folder=RESULTS/'predictions/Ma-Siamese-NativeValidation_TIFS22'
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'COMPLETE.json'
    if marker.exists():
        for name,expected in read(marker)['files_sha256'].items():
            if digest(folder/name)!=expected:
                raise ValueError('Preserve Ma target predictions')
        return
    immutable(EVIDENCE/'MA_TARGET_EVALUATION_REGISTRATION.json',dict(status='FROZEN_BEFORE_TARGET_ACCESS',source_cohort_seal_sha256=digest(seal),registration_sha256=digest(MA_REG),evaluation_code_sha256=digest(HERE/'ma_evaluate.py'),all_seeds=[5101,5102,5103],scenarios=[f'D{i}' for i in range(1,11)],fixed_classes=list(range(10)),historical_target=True,target_selection=False))
    raw=legacy_data().target('TIFS22',0,seal)
    module=implementation()
    rows=[]
    for job,result in zip(jobs,fits):
        setup(job['seed'])
        model=module.SpecSiamese().cuda().eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        for task,block in raw.items():
            outputs=[]
            with torch.inference_mode():
                for values in np.array_split(block['x'],max(1,(len(block['x'])+127)//128)):
                    tensor=torch.from_numpy(np.ascontiguousarray(values)).cuda()
                    outputs.append(clean_logits(model,module,tensor).softmax(1).cpu().numpy())
            probabilities=np.concatenate(outputs)
            pred=probabilities.argmax(1)
            filename=job['id']+'_'+task+'.npz'
            np.savez_compressed(folder/filename,probabilities=probabilities,pred=pred,y=block['y'],ids=block['ids'],rx=block['rx'])
            rows.append(dict(dataset='TIFS22',direction='',method=job['method'],fold=0,seed=job['seed'],task=task,rx=0,packets=len(pred),job_id=job['id'],source_diagnostic_pass=result['G3_diagnostic_pass'],prediction_file=filename,**statistics(block['y'],pred,10)))
        del model
        torch.cuda.empty_cache()
    write_csv(folder/'PER_RX_METRICS.csv',rows)
    immutable(marker,dict(status='COMPLETE',source_seal_sha256=digest(seal),all_fixed_seeds_and_scenarios=True,G1='PARTIAL',G2='PENDING',files_sha256={path.name:digest(path) for path in folder.iterdir() if path.suffix in ('.csv','.npz')}))
    print('All3 Ma seeds x10 fixed historical scenarios evaluated; qualification remains separate',flush=True)


if __name__=='__main__':
    main()
