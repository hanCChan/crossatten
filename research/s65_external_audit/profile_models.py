"""Actual synthetic forward accounting. Does not time a GPU busy with training."""
from audit_common import *
import numpy as np
import torch
from torch import nn
from shen_tifs22_native import Extractor
from native_models import LengthVersatileCNN,WiSigCNN
from ma_repair import implementation
from cai_models import Student,Teacher,materialize


def main():
    torch.set_num_threads(2)
    variants=[('Shen-TIFS22-Triplet-CIS',Extractor(65),[1,1,102,62],'native CIS256 at1MHz'),('Shen-Length-Versatile-CNN',LengthVersatileCNN(10,65),[1,1,64,62],'CIS64 at250kHz after fixed resampling'),('WiSigCNN-ManyRx',WiSigCNN(10,65),[1,2,256],'unit-power IQ256'),('WiSigCNN-ManySig',WiSigCNN(6,65),[1,2,256],'unit-power IQ256'),('Ma-Siamese-NativeValidation',implementation().SpecSiamese(),[1,1,52,127],'log-amplitude spectrogram128/hop64')]
    variants.extend((('Cai-Student-ManySig',materialize(Student(6)),[1,2,256],'equalized native or w0 adapted IQ256; same inference model'),('Cai-Student-ManyRx',materialize(Student(10)),[1,2,256],'w0 adapted IQ256'),('Cai-Teacher-TrainingOnly',materialize(Teacher(6),teacher=True),[1,1,256],'Fourier phase; teacher excluded from student inference')))
    rows=[]
    details={}
    for name,model,shape,representation in variants:
        layers=[]
        handles=[]
        def hook(module,inputs,output):
            if isinstance(module,(nn.Conv1d,nn.Conv2d)):
                macs=output.numel()*module.in_channels//module.groups*np.prod(module.kernel_size)
            else:
                macs=output.numel()*module.in_features
            layers.append(dict(type=type(module).__name__,input_shape=list(inputs[0].shape),output_shape=list(output.shape),MACs=int(macs)))
        for module in model.modules():
            if isinstance(module,(nn.Conv1d,nn.Conv2d,nn.Linear)):
                handles.append(module.register_forward_hook(hook))
        model.eval()
        with torch.inference_mode():
            model(torch.zeros(shape))
        for handle in handles:
            handle.remove()
        details[name]=layers
        inactive=sum(parameter.numel() for parameter in model.conv4.parameters()) if isinstance(model,Student) else 0
        rows.append(dict(method=name,parameters=sum(parameter.numel() for parameter in model.parameters()),inactive_registered_parameters=inactive,neural_MACs=sum(layer['MACs'] for layer in layers),batch=1,representation=representation,MAC_scope='actual Conv1D/Conv2D and Linear forward including repeated complex-convolution branches; excludes normalization, FFT/resampling, pooling, kNN and non-MAC operations',latency_status='PENDING_IDLE_GPU_MEASUREMENT',hardware='local RTX4060 required for subsequent timing',training_timing_used_as_inference=False))
    write_csv(RESULTS/'MODEL_COST_ACCOUNTING.csv',rows)
    write(EVIDENCE/'MODEL_FORWARD_ACCOUNTING.json',dict(status='ACTUAL_FORWARD_COUNTS_COMPLETE_TIMING_PENDING',time=now(),layers=details,scientific_IQ_loaded=False,concurrent_GPU_timing_performed=False))
    for row in rows:
        print(row['method'],row['parameters'],row['neural_MACs'],flush=True)


if __name__=='__main__':
    main()
