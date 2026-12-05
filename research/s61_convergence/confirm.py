"""Once-only post-freeze confirmation, explicitly authorized in the new user roadmap."""
from c61_common import *
import engine as e,core_models as cm
from core_models import torch,np
import h5py,math


def gate():
    f=read(FINAL)
    if f['status']!='FROZEN':raise PermissionError('Final model is not frozen')
    complete=read(OUT/'COMPLETION_CHECK.json')
    if complete['status']!='COMPLETE_TABLES':raise PermissionError('Five-entry baseline qualification is incomplete')
    if not read(REG)['post_freeze_protected_confirmation_authorized']:raise PermissionError('No explicit new-stage authority')
    seal=read(PUB/'FINAL_CORE_ALL_FITS_SEAL.json')
    if seal['status']!='ALL_COMPLETE':raise PermissionError('Final core cohort incomplete')
    return f


def run():
    final=gate();protocol=read(ROOT/'configs/protocol.json');names=protocol['blind_receivers_never_open']
    assert names==['b200_2','b200_mini_2','b210_2','n210_2','n210_3','pluto_2']
    jobs=[j for j in read(PUB/'FINAL_CORE_REGISTRATION.json')['jobs'] if j['dataset']=='TMC']
    assert len(jobs)==12
    # Never change the legacy guard. This separate, explicit stage supersedes the old
    # no-access research scope only after every final-model decision is irrevocably bound.
    reg=PUB/'PROTECTED_CONFIRMATION_REGISTRATION.json'
    frozen=dict(status='FROZEN_AUTHORIZED',authority='User supplied follow-up instruction10: after final model freeze arrange protected-RX independent confirmation; no retuning',
        final_config_sha256=digest(FINAL),table_completion_sha256=digest(OUT/'COMPLETION_CHECK.json'),
        receivers=names,jobs=jobs,checkpoint_sha256={j['id']:digest(RUNS/j['id']/'model.pt') for j in jobs},
        rows_per_TX=200,row_selection_seed=20261012,purpose='post-freeze confirmation only; no checkpoint/LR/BN/model/recipe choice',
        disclosure='These RX were used by paper1; independent of current final-model selection, not globally never seen data',
        legacy_guard_changed=False)
    immutable(reg,frozen)
    folder=OUT/'PROTECTED_CONFIRMATION';folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'COMPLETE.json'
    if marker.exists():
        assert read(marker)['registration_sha256']==digest(reg)
        for file,h in read(marker)['files_sha256'].items():assert digest(folder/file)==h
        return
    from xa.data import select_rows
    from sklearn.metrics import f1_score
    rows=[];input_files={}
    for rx in names:
        filename=protocol['dataset']['file_pattern'].format(rx=rx)
        paths=[base/filename for base in (ROOT/'data/raw',Path('D:/crossatten/stage_1/data/raw'),Path('D:/crossatten/data/raw'))]
        path=next((p for p in paths if p.is_file()),None)
        if path is None:raise FileNotFoundError('Protected input is still unopened; missing '+filename)
        event(role='authorized_post_freeze_protected_confirmation',rx=rx,registration_sha256=digest(reg))
        checksum=digest(path);input_files[rx]=dict(path=str(path),sha256=checksum)
        with h5py.File(path,'r') as f:
            labels=np.asarray(f['label']).reshape(-1).astype(np.int64);ids=select_rows(labels,20261012,200)
            x=np.asarray(f['data'][ids],dtype=np.float32).reshape(2000,2,8192);y=labels[ids]-31
        assert np.array_equal(np.bincount(y,minlength=10),np.full(10,200)) and np.isfinite(x).all()
        for j in jobs:
            e.verify_fit(j);out=folder/(rx+'__'+j['id']+'.npz')
            if out.exists():
                with np.load(out,allow_pickle=False) as p:
                    assert str(p['input_sha256'])==checksum and str(p['config_sha256'])==digest(FINAL)
                    assert np.array_equal(p['rows'],ids) and np.array_equal(p['y'],y);pred=p['pred']
            else:
                cm.setup(j['seed']);m=cm.build(j['config'],j['seed'],'TMC',j['control']).cuda().eval()
                m.load_state_dict(torch.load(RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True))
                logits=np.concatenate([e.predict(m,torch.from_numpy(np.ascontiguousarray(v)).cuda()).cpu().numpy() for v in np.array_split(x,math.ceil(len(y)/128))])
                pred=logits.argmax(1);np.savez_compressed(out,logits=logits,pred=pred,y=y,rows=ids,input_sha256=checksum,config_sha256=digest(FINAL))
                del m;torch.cuda.empty_cache()
            rows.append(dict(rx=rx,fold=j['fold'],seed=j['seed_label'],method='FR' if j['control'] else 'HStem',packets=len(y),
                accuracy_pct=100*float((pred==y).mean()),macro_f1_pct=100*f1_score(y,pred,average='macro',zero_division=0)))
    write_csv(folder/'PER_RX_FIT.csv',rows);write(folder/'INPUT_PROVENANCE.json',input_files)
    write(marker,dict(status='COMPLETE',registration_sha256=digest(reg),receivers=6,unique_packets=12000,packet_decisions=144000,
        all_frozen_weights_preserved=True,no_post_confirmation_retuning=True,
        files_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix in ('.csv','.npz','.json') and p.name!='COMPLETE.json'}))


if __name__=='__main__':run()
