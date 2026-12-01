"""Fail before opener invocation for excluded receivers or non-source roles."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
PROTOCOL=json.loads((ROOT/'configs/protocol.json').read_text(encoding='utf-8'))

def require_source(fold,receiver,role,filename=''):
    candidate=(receiver+' '+str(filename)).lower()
    if any(rx in candidate for rx in PROTOCOL['blind_receivers_never_open']):
        raise PermissionError('Protected receiver: opener not called')
    sources=next(row['source'] for row in PROTOCOL['folds'] if row['fold']==fold)
    if role not in ('source_train','source_validation') or receiver not in sources:
        raise PermissionError('Source-only engineering policy: opener not called')
    if Path(filename).name.lower()!=receiver.lower()+'_train.h5':
        raise PermissionError('Claimed receiver and requested source filename disagree')

def require_selected_row(role,index):
    if not isinstance(index,int):raise PermissionError('A registered selected-row index is required')
    if role=='source_train' and 0<=index<160:return
    if role=='source_validation' and 160<=index<200:return
    raise PermissionError('Training and source-validation selected rows must remain disjoint')

def guarded_open(fold,receiver,role,filename,opener):
    require_source(fold,receiver,role,filename)
    return opener(filename)

def test_permissions():
    calls=[]
    opener=lambda filename:calls.append(filename) or 'synthetic-placeholder'
    allowed=denied=0
    for fold in (0,1):
        sources=next(row['source'] for row in PROTOCOL['folds'] if row['fold']==fold)
        for receiver in sources:
            for role in ('source_train','source_validation'):
                assert guarded_open(fold,receiver,role,receiver+'_train.h5',opener)=='synthetic-placeholder';allowed+=1
        targets=next(row['dev_val'] for row in PROTOCOL['folds'] if row['fold']==fold)
        cases=[(rx,'source_train',rx+'_train.h5') for rx in targets]
        cases += [(rx,'source_train','Location_A_'+rx+'_test.h5') for rx in PROTOCOL['blind_receivers_never_open']]
        cases += [(sources[0],role,sources[0]+'_test.h5') for role in ('target','dev_val','confirm','blind')]
        cases += [(sources[0],'source_train',targets[0]+'_train.h5'),(sources[0],'source_train',sources[0]+'_test.h5')]
        for rx,role,filename in cases:
            before=len(calls)
            try:guarded_open(fold,rx,role,filename,opener)
            except PermissionError:denied+=1
            else:raise AssertionError((fold,rx,role,filename))
            assert len(calls)==before
    for role,index in (('source_train',0),('source_train',159),('source_validation',160),('source_validation',199)):
        require_selected_row(role,index)
    row_denied=0
    for role,index in (('source_train',160),('source_train',-1),('source_validation',159),('source_validation',200),('target',0)):
        try:require_selected_row(role,index)
        except PermissionError:row_denied+=1
        else:raise AssertionError((role,index))
    return dict(allowed_source_calls=allowed,denied_before_opener=denied,selected_partition_denials=row_denied,real_files_opened=0,
                scope='Mock opener gate, not a completed real training data loader')
