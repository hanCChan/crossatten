"""Check official I/Q layout and fail-closed data guards using synthetic HDF5."""
from dataset import *


def check():
    folder=EXEC/"technical_data_checks"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"synthetic_source.h5"
    shape=(4000,16384)
    base=np.sin(np.arange(16384,dtype=np.float32)/43)
    with h5py.File(path,"w") as f:
        data=f.create_dataset("data",shape=shape,dtype="f4",chunks=(32,16384),compression="lzf")
        for start in range(0,4000,32):
            data[start:start+32]=base[None,:]+np.arange(start,start+32,dtype=np.float32)[:,None]/1000
        f.create_dataset("label",data=np.repeat(np.arange(31,41),400)[None,:])
    seen={}
    x,y,rows,info=inspect("source",path,seen)
    if not (x.shape==(4000,2,8192) and len(seen)==4000 and np.array_equal(x[0,0],base[:8192])
            and np.array_equal(x[0,1],base[8192:]) and y[0]==0 and y[-1]==9
            and rows[3999]["physical_tx"]==40):
        raise ValueError("Synthetic official-layout recovery differs")
    expected_train=np.concatenate([np.flatnonzero(y==k)[:360] for k in range(10)])
    expected_validation=np.concatenate([np.flatnonzero(y==k)[360:] for k in range(10)])
    if len(expected_train)!=3600 or len(expected_validation)!=400 or np.intersect1d(expected_train,expected_validation).size:
        raise ValueError("Source split overlap")
    del x
    try:
        inspect("source",path,seen)
    except ValueError as error:
        if "Repeated model-input packet" not in str(error):
            raise
    else:
        raise ValueError("Duplicate packet guard failed")
    with h5py.File(path,"a") as f:
        f["label"][0,-1]=0
    try:
        inspect("source",path,{})
    except ValueError as error:
        if "Expected TX31--40" not in str(error):
            raise
    else:
        raise ValueError("Label identity guard failed")
    with h5py.File(path,"a") as f:
        f["label"][0,-1]=40
        f.create_dataset("session_id",data=np.zeros(4000,dtype=np.int32))
    try:
        inspect("source",path,{})
    except ValueError as error:
        if "record-aware split" not in str(error):
            raise
    else:
        raise ValueError("Record metadata guard failed")
    result=dict(status="PASS_SYNTHETIC",concatenated_iq_layout=True,physical_tx_mapping=True,
        source_split_disjoint=True,duplicate_packet_rejected=True,wrong_labels_rejected=True,
        available_record_metadata_forces_protocol_review=True,scientific_iq_files_read=0,formal_fits=0,
        source_code_sha256=digest(Path(__file__)),dataset_code_sha256=digest(HERE/"dataset.py"))
    write_json(PUB/"S53_DATA_ENTRY_CHECK.json",result)
    path.unlink()
    print("S53 synthetic HDF5 entry checks passed; no scientific data opened",flush=True)


if __name__=="__main__":
    check()
