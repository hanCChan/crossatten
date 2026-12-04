"""Acquire only the eleven authorized S53 files and freeze their packet identities."""
from pathlib import Path
from hashlib import file_digest,sha256
from zipfile import ZipFile
from collections import Counter
import argparse
import csv
import json
import shutil
import os
import zlib

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
EXEC=Path("D:/crossatten/.execution-s53")
PUB=HERE/"evidence"
RAW=Path("D:/crossatten/data/shen_tifs2022")
SCENARIOS=[
    dict(id="D1",file="A.h5",channel="static",los=True),
    dict(id="D2",file="B.h5",channel="static",los=True),
    dict(id="D3",file="C.h5",channel="static",los=True),
    dict(id="D4",file="D.h5",channel="static",los=False),
    dict(id="D5",file="E.h5",channel="static",los=False),
    dict(id="D6",file="F.h5",channel="static",los=False),
    dict(id="D7",file="B_walk.h5",channel="object_moving",los=True),
    dict(id="D8",file="F_walk.h5",channel="object_moving",los=False),
    dict(id="D9",file="moving_office.h5",channel="transmitter_moving",los=True),
    dict(id="D10",file="moving_meeting_room.h5",channel="transmitter_moving",los=False)]
FILES={"source":"Dataset/Test/dataset_residential.h5",
       **{s["id"]:"Dataset/Test/channel_problem/"+s["file"] for s in SCENARIOS}}


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def write_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    temp.replace(path)


def write_csv(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def locate(root):
    all_names={Path(p).name.casefold():role for role,p in FILES.items()}
    found={}
    for directory,subdirs,files in os.walk(root,followlinks=False):
        subdirs[:]=[s for s in subdirs if s not in (".git",".venv","node_modules","__pycache__")]
        for name in files:
            role=all_names.get(name.casefold())
            if role is None:
                continue
            path=Path(directory)/name
            if role!="source" and "channel_problem" not in [p.casefold() for p in path.parts]:
                continue
            if role in found and path.resolve()!=found[role].resolve():
                if digest(path)!=digest(found[role]):
                    raise ValueError(f"Different candidate files for {role}: {path}, {found[role]}")
            found[role]=path
    return found


def unpack(archive,root):
    with ZipFile(archive) as z:
        for role,relative in FILES.items():
            matches=[i for i in z.infolist() if not i.is_dir() and i.filename.replace("\\","/").casefold().endswith(relative.casefold())]
            if len(matches)!=1:
                raise ValueError(f"Official ZIP has {len(matches)} matches for {relative}")
            item=matches[0]
            dest=root/relative
            if dest.exists():
                checksum=0
                with dest.open("rb") as f:
                    for part in iter(lambda:f.read(1024*1024),b""):
                        checksum=zlib.crc32(part,checksum)
                if dest.stat().st_size!=item.file_size or checksum!=item.CRC:
                    raise ValueError(f"Existing raw file differs from official archive member: {dest}")
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(".partial")
            with z.open(item) as source,temp.open("wb") as target:
                shutil.copyfileobj(source,target,1024*1024)
            if temp.stat().st_size!=item.file_size:
                raise ValueError(f"Incomplete extraction {relative}")
            temp.replace(dest)


def inspect(role,path,seen):
    expected=4000 if role=="source" else 2000
    per_class=expected//10
    with h5py.File(path,"r") as f:
        if "data" not in f or "label" not in f:
            raise ValueError(f"Official keys absent in {role}")
        labels=np.asarray(f["label"]).reshape(-1)
        if not np.isfinite(labels).all() or not np.array_equal(labels,labels.astype(np.int64)):
            raise ValueError("Invalid device labels")
        labels=labels.astype(np.int64)
        if labels.shape!=(expected,) or Counter(labels.tolist())!={tx:per_class for tx in range(31,41)}:
            raise ValueError(f"Expected TX31--40 with {per_class} packets each in {role}")
        data=f["data"]
        if data.shape!=(expected,16384) or data.dtype.kind not in ("f","i","u"):
            raise ValueError(f"Official concatenated-I/Q layout mismatch: {role}/{data.shape}/{data.dtype}")
        datasets={}
        f.visititems(lambda name,obj:datasets.update({name:dict(shape=list(obj.shape),dtype=str(obj.dtype))})
                     if isinstance(obj,h5py.Dataset) else None)
        record_names={"record_id","capture_id","session_id","packet_timestamp","recording_id","session","timestamp"}
        record_keys=[k for k in datasets if Path(k).name.casefold() in record_names]
        record_keys.extend("@"+k for k in f.attrs if k.casefold() in record_names)
        if record_keys and role=="source":
            raise ValueError(f"Source record metadata available, define record-aware split before fitting: {record_keys}")
        x=np.empty((expected,2,8192),dtype=np.float32)
        rows=[]
        for start in range(0,expected,64):
            payload=np.asarray(data[start:start+64])
            if not np.isfinite(payload).all():
                raise ValueError(f"Nonfinite IQ in {role}")
            values=payload.reshape(len(payload),2,8192).astype(np.float32)
            if not np.isfinite(values).all() or np.any(np.sum(values.astype(np.float64)**2,axis=(1,2))<=0):
                raise ValueError(f"Nonfinite or zero-energy model input in {role}")
            x[start:start+len(values)]=values
            for k,sample in enumerate(values,start):
                identity=sha256(np.ascontiguousarray(sample).tobytes()).hexdigest()
                if identity in seen:
                    raise ValueError(f"Repeated model-input packet: {role}/{k} matches {seen[identity]}")
                seen[identity]=[role,k,int(labels[k])]
                rows.append(dict(dataset=role,hdf_row=k,physical_tx=int(labels[k]),label=int(labels[k]-31),
                                 iq_float32_sha256=identity))
        info=dict(role=role,path=str(path.resolve()),bytes=path.stat().st_size,sha256=digest(path),
                  datasets=datasets,attributes={k:str(v) for k,v in f.attrs.items()},
                  packets=expected,record_metadata_keys=record_keys,iq_layout="I[0:8192],Q[8192:16384]",
                  preprocessing_evidence="official loader only unpacks I/Q; capture-stage CFO processing not specified by loader")
    return x,labels-31,rows,info


def prepare(root,archive=None):
    PUB.mkdir(parents=True,exist_ok=True)
    EXEC.mkdir(parents=True,exist_ok=True)
    if archive:
        unpack(archive,root)
    paths=locate(root)
    missing=[p for role,p in FILES.items() if role not in paths]
    if missing:
        write_json(PUB/"S53_DATA_STATUS.json",dict(status="MISSING_FILES",root=str(root),missing=missing,formal_fits=0))
        raise FileNotFoundError("Missing S53 raw files: "+", ".join(missing))
    existing=PUB/"S53_DATA_FREEZE.json"
    if existing.exists():
        freeze=json.loads(existing.read_text(encoding="utf-8"))
        files=PUB/"S53_FILES.json"
        if freeze["status"]!="DATA_VERIFIED" or digest(files)!=freeze["files_sha256"]:
            raise ValueError("Existing data freeze differs")
        previous=json.loads(files.read_text(encoding="utf-8"))
        for item in previous:
            if digest(paths[item["role"]])!=item["sha256"]:
                raise ValueError("Existing frozen raw data changed")
        for item in freeze["arrays"].values():
            if digest(item["path"])!=item["sha256"] or digest(PUB/item["ledger"])!=item["ledger_sha256"]:
                raise ValueError("Existing packet cache or ledger changed")
        print("Existing S53 data freeze verified; no packet caches overwritten",flush=True)
        return
    seen={}
    file_info=[]
    frozen={}
    for role in FILES:
        x,y,rows,info=inspect(role,paths[role],seen)
        file_info.append(info)
        if role=="source":
            # The source file has no capture/session identifiers. Fixed per-TX row split.
            train=np.concatenate([np.flatnonzero(y==k)[:360] for k in range(10)])
            valid=np.concatenate([np.flatnonzero(y==k)[360:] for k in range(10)])
            parts={"train":train,"validation":valid}
        else:
            parts={role:np.arange(len(y))}
        for name,indices in parts.items():
            folder=EXEC/("source" if name in ("train","validation") else "target")
            folder.mkdir(exist_ok=True)
            path=folder/f"{name}.npz"
            temp=path.with_suffix(".tmp.npz")
            np.savez(temp,x=x[indices],y=y[indices])
            temp.replace(path)
            ledger=PUB/f"S53_{name.upper()}_PACKETS.csv"
            write_csv(ledger,[dict(**rows[i],split=name) for i in indices])
            frozen[name]=dict(path=str(path),sha256=digest(path),packets=len(indices),
                              ledger=ledger.name,ledger_sha256=digest(ledger))
    write_json(PUB/"S53_FILES.json",file_info)
    write_json(PUB/"S53_DATA_FREEZE.json",dict(status="DATA_VERIFIED",files_sha256=digest(PUB/"S53_FILES.json"),
               arrays=frozen,classes={str(k):k+31 for k in range(10)},scenarios=SCENARIOS,
               train_per_tx=360,validation_per_tx=40,target_per_tx_per_scene=200,
               source_split="first 360 rows per TX train, last 40 validation; packet-level",
               unique_model_input_packets=len(seen),data_identity="Shen TIFS 2022 only; no TMC2024 source mixing"))
    write_json(PUB/"S53_DATA_STATUS.json",dict(status="DATA_VERIFIED",formal_fits=0,missing=[]))
    print("S53 DATA_VERIFIED: 3600 train,400 source validation,20000 targets",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=RAW)
    p.add_argument("--zip",type=Path)
    a=p.parse_args()
    prepare(a.root,a.zip)
