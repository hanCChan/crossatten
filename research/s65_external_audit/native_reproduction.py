"""Author checkpoint parity and the original enrollment/100-packet test protocol.

This is a separately registered native validation. Its pretrained weights and
target scores never initialize or tune our closed-set source training.
"""
from audit_common import *
import subprocess
import shutil
import struct
import zlib
from zipfile import ZipFile
import h5py
import numpy as np
import torch
from torch import nn
from sklearn.neighbors import KNeighborsClassifier
from shen_tifs22_native import Extractor, cis
from train import setup, statistics

SCENES = [('D1','A.h5'),('D2','B.h5'),('D3','C.h5'),('D4','D.h5'),('D5','E.h5'),('D6','F.h5'),('D7','B_walk.h5'),('D8','F_walk.h5'),('D9','moving_office.h5'),('D10','moving_meeting_room.h5')]


def load(path, first, stop):
    with h5py.File(path, 'r') as handle:
        labels = np.asarray(handle['label']).astype(np.int64).reshape(-1)
        rows = np.sort(np.concatenate([np.flatnonzero(labels == label)[first:stop] for label in range(31,41)]))
        if len(rows) != 10*(stop-first):
            raise ValueError('Original protocol packet support differs')
        raw = np.asarray(handle['data'][rows])
    return np.stack((raw[:,:8192], raw[:,8192:]), 1).astype(np.float32), labels[rows]-31, rows


@torch.inference_mode()
def embeddings(model, x):
    return np.concatenate([model(cis(torch.from_numpy(block).cuda())).cpu().numpy() for block in np.array_split(x, max(1,(len(x)+127)//128))])


def main():
    marker = EVIDENCE/'NATIVE_TIFS22_AUTHOR_VALIDATION.json'
    if marker.exists():
        value = read(marker)
        for path, expected in value['files_sha256'].items():
            if digest(path) != expected:
                raise ValueError('Preserve native author validation')
        print('Native author validation already verified', flush=True)
        return
    setup(65066)
    directory = EXEC/'native_author_validation'
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory/'Extractor_1.h5'
    with ZipFile('D:/crossatten/LoRa_RFFI.zip') as archive:
        item = archive.getinfo('models/Extractor_1.h5')
        if not checkpoint.exists():
            if item.compress_type == 9:
                from inflate64 import Inflater
                # Read the single known ZIP member; never extract arbitrary paths.
                with Path('D:/crossatten/LoRa_RFFI.zip').open('rb') as handle:
                    handle.seek(item.header_offset)
                    header = handle.read(30)
                    if header[:4] != b'PK\x03\x04':
                        raise ValueError('Invalid ZIP local header')
                    name_bytes, extra_bytes = struct.unpack_from('<HH', header, 26)
                    handle.seek(name_bytes+extra_bytes, 1)
                    compressed = handle.read(item.compress_size)
                payload = Inflater().inflate(compressed)
                if len(payload) != item.file_size or zlib.crc32(payload) != item.CRC:
                    raise ValueError('Author checkpoint ZIP size/CRC mismatch')
                checkpoint.write_bytes(payload)
                del payload, compressed
            else:
                with archive.open(item) as source, checkpoint.open('wb') as target:
                    shutil.copyfileobj(source, target)
        if checkpoint.stat().st_size != item.file_size:
            raise ValueError('Incomplete author checkpoint extraction')
        archive_entry = dict(member=item.filename, bytes=item.file_size, CRC32=item.CRC, sha256=digest(checkpoint))
    raw = Path('D:/crossatten/data/shen_tifs2022/Dataset/Test')
    input_files = {'enrollment':raw/'dataset_residential.h5', **{name:raw/'channel_problem'/file for name,file in SCENES}}
    registration = dict(status='FROZEN_NATIVE_AUTHOR_CHECKPOINT_VALIDATION', checkpoint=archive_entry, inputs_sha256={name:digest(path) for name,path in input_files.items()}, source_devices=list(range(31,41)), enrollment_packets_per_device=100, enrollment_range=[0,100], test_packets_per_device=100, test_range=[0,100], K=15, benchmark_registration_sha256=digest(REGISTRATION), benchmark_checkpoint_initialization='from scratch, author weights never transferred', published_accuracy_comparison='pending extraction of matching native paper condition; no invented numeric reference', protected_RX_access=False)
    immutable(EVIDENCE/'NATIVE_AUTHOR_REGISTRATION.json', registration)
    exported = directory/'author_weights.npz'
    source = Path('D:/crossatten/.execution-s65/references/lora_official/Openset_RFFI_TIFS/deep_learning_models.py')
    subprocess.run(['D:/crossatten/.venv-s24-parity/Scripts/python.exe', str(HERE/'author_checkpoint_reference.py'), str(source), str(checkpoint), str(exported)], check=True, timeout=180)
    model = Extractor(65066).cuda().eval()
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Conv2d)]+[layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    with np.load(exported) as pack:
        with torch.no_grad():
            for index, layer in enumerate(layers):
                weight = pack[f'w{index}']
                weight = weight.transpose(3,2,0,1) if isinstance(layer, nn.Conv2d) else weight.T
                layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(weight)).cuda())
                layer.bias.copy_(torch.from_numpy(pack[f'b{index}']).cuda())
            observed = model(torch.from_numpy(pack['x'].transpose(0,3,1,2).copy()).cuda()).cpu().numpy()
        error = float(np.max(np.abs(observed-pack['output'])))
        if error > 2e-5:
            raise ValueError('Author checkpoint tensor transfer failed')
    x, y, rows = load(input_files['enrollment'], 0, 100)
    knn = KNeighborsClassifier(n_neighbors=15, metric='euclidean', n_jobs=2)
    knn.fit(embeddings(model,x), y)
    output = RESULTS/'native_author_tifs22'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, _ in SCENES:
        x, y, rows = load(input_files[name], 0, 100)
        probability = knn.predict_proba(embeddings(model,x))
        prediction = probability.argmax(1)
        np.savez_compressed(output/(name+'.npz'), y=y, pred=prediction, probabilities=probability, raw_rows=rows)
        result = statistics(y,prediction,10)
        records.append(dict(paper_id='shen_tifs2022', method_family_id='shen_tifs22_triplet', scenario=name, protocol='author_Extractor1;enroll100;test100;devices31..40;K15', original_paper_accuracy_pct='', reproduced_accuracy_pct=result['accuracy_pct'], difference_pp='', validation_type='AUTHOR_CHECKPOINT_AND_ORIGINAL_TEST_PROTOCOL', limitation='matching figure numeric reference not yet extracted; this is not a fresh native training replication', **{key:value for key,value in result.items() if key!='accuracy_pct'}))
        print(now(), 'AUTHOR_NATIVE', name, result['accuracy_pct'], flush=True)
    write_csv(RESULTS/'NATIVE_REPRODUCTION.csv', records)
    record = dict(status='PASS_ALTERNATE_AUTHOR_WEIGHT_EVIDENCE', time=now(), parity_max_absolute_error=error, checkpoint_sha256=digest(checkpoint), native_protocol_evaluations=10, fresh_native_training_performed=False, benchmark_training_initialization_unchanged=True, author_results_not_counted_as_benchmark_methods=True, limitation='G2 uses original author weights, cross-framework parity and original enrollment/test evaluation; published figure values need condition-matched extraction', files_sha256={str(path):digest(path) for path in [EVIDENCE/'NATIVE_AUTHOR_REGISTRATION.json', RESULTS/'NATIVE_REPRODUCTION.csv', *sorted(output.glob('*.npz'))]})
    write(marker, record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
